// SPDX-License-Identifier: MIT
//! Synchronous file-backed `BlockStorage`, cheat spec parsing, and `MachineFactory`.

use std::any::Any;
use std::fs;
use std::path::{Path, PathBuf};

#[cfg(feature = "sys-32x")]
use wasmulator_32x::{
    Sega32xConfig, Sega32xMachine, Sega32xPadMode, Sega32xRegion, Sega32xVideoOptions,
};
#[cfg(feature = "sys-amiga")]
use wasmulator_amiga::{
    AmigaAudioFilterMode, AmigaConfig, AmigaDeinterlaceMode, AmigaMachine, AmigaModel, AmigaRegion,
    AmigaSmokeScenario,
};
#[cfg(feature = "sys-atari")]
use wasmulator_atari::{
    AtariConfig, AtariController, AtariMachine, AtariModel, AtariPokeyMode, AtariRegion,
    AtariSmokeScenario,
};
#[cfg(feature = "sys-c64")]
use wasmulator_c64::{C64Config, C64Machine, C64Region, C64SmokeScenario, SidModel};
#[cfg(any(
    feature = "sys-psx",
    feature = "sys-pce",
    feature = "sys-saturn",
    feature = "sys-dos",
    feature = "sys-fmtowns",
    feature = "sys-mcd"
))]
use wasmulator_cdrom_drive::parse_cue;
#[cfg(feature = "sys-dc")]
use wasmulator_cdrom_drive::parse_gdi;
#[cfg(any(feature = "sys-psx", feature = "sys-saturn", feature = "sys-mcd"))]
use wasmulator_cdrom_drive::parse_m3u;
#[cfg(any(
    feature = "sys-psx",
    feature = "sys-saturn",
    feature = "sys-dos",
    feature = "sys-fmtowns",
    feature = "sys-mcd"
))]
use wasmulator_cdrom_drive::OpenedDisc;
#[cfg(feature = "sys-coleco")]
use wasmulator_coleco::{
    ColecoBiosMode, ColecoConfig, ColecoControllerMode, ColecoMachine, ColecoRegion,
    ColecoSmokeScenario,
};
use wasmulator_core_api::{
    BlockStorage, CheatEntry, Machine, MemoryBlockStorage, ResetKind, StorageError, SystemId,
};
#[cfg(feature = "sys-cps")]
use wasmulator_cps::{CpsBoardProfile, CpsConfig, CpsMachine, CpsRegion, CpsRotation};
#[cfg(feature = "sys-dc")]
use wasmulator_dc::{DcCableKind, DcConfig, DcMachine, DcMapleSlotKind, DcRegion, DcVideoOptions};
#[cfg(feature = "sys-dos")]
use wasmulator_dos::{DosConfig, DosMachine, DosProfile, SmokeCase as DosSmokeCase};
#[cfg(feature = "sys-fmtowns")]
use wasmulator_fmtowns::{
    FmTownsConfig, FmTownsMachine, FmTownsProfile, FmTownsScanlineMode, FmTownsSmokeScenario,
};
#[cfg(feature = "sys-gb")]
use wasmulator_gb::{
    GbConfig, GbHardwareProfile, GbMachine, DMG_PALETTE_CLASSIC_OLIVE, DMG_PALETTE_GRAYSCALE,
    DMG_PALETTE_POCKET_GRAY,
};
#[cfg(feature = "sys-gba")]
use wasmulator_gba::{GbaConfig, GbaMachine};
#[cfg(feature = "sys-lynx")]
use wasmulator_lynx::{
    LynxBiosMode, LynxConfig, LynxMachine, LynxModel, LynxOrientation, LynxSmokeScenario,
};
#[cfg(feature = "sys-mcd")]
use wasmulator_mcd::{
    McdConfig, McdDeinterlaceMode, McdMachine, McdPadMode, McdRegion, McdSmokeCase, McdVideoOptions,
};
#[cfg(feature = "sys-md")]
use wasmulator_md::{MdConfig, MdMachine, MdPadMode, MdRegionSetting, MdVideoOptions};
#[cfg(feature = "sys-msx")]
use wasmulator_msx::megarom::MapperKind;
#[cfg(feature = "sys-msx")]
use wasmulator_msx::{MsxConfig, MsxMachine, MsxProfile, MsxRegion};
#[cfg(feature = "sys-n64")]
use wasmulator_n64::{
    N64Config, N64Machine, N64PakKind, N64RdpMode, N64Region, N64VideoOptions, RspMode,
};
#[cfg(feature = "sys-nds")]
use wasmulator_nds::{crc16_nds, NdsConfig, NdsMachine, NDS_HEADER_BYTES};
#[cfg(feature = "sys-neogeo")]
use wasmulator_neogeo::{
    NeoGeoBiosMode, NeoGeoConfig, NeoGeoMachine, NeoGeoMachineMode, NeoGeoRegion,
};
#[cfg(feature = "sys-nes")]
use wasmulator_nes::{NesConfig, NesMachine, NesRegion};
#[cfg(feature = "sys-ngp")]
use wasmulator_ngp::{NgpBiosMode, NgpConfig, NgpLanguage, NgpMachine, NgpModel, NgpMonoPalette};
#[cfg(feature = "sys-pc88")]
use wasmulator_pc88::{Pc88BootMode, Pc88Config, Pc88Machine, Pc88Profile};
#[cfg(feature = "sys-pc98")]
use wasmulator_pc98::{Pc98Config, Pc98Machine, Pc98Profile, Pc98SoundBoard};
#[cfg(feature = "sys-pce")]
use wasmulator_pce::{
    PceColorSpace, PceConfig, PceHardwareProfile, PceMachine, PcePadConfig, PcePadMode,
    PceVideoOptions,
};
#[cfg(feature = "sys-psp")]
use wasmulator_psp::{PspConfig, PspMachine};
#[cfg(feature = "sys-psx")]
use wasmulator_psx::{PsxConfig, PsxControllerMode, PsxMachine, PsxRegion, PsxVideoOptions};
use wasmulator_runtime::{CheatEngine, LruBlockCache, DEFAULT_WASM_CACHE_BLOCKS};
#[cfg(feature = "sys-x68k")]
use wasmulator_runtime::{WCOV_HEADER_LEN, WCOV_MAGIC};
#[cfg(feature = "sys-saturn")]
use wasmulator_saturn::{
    SaturnCartSlot, SaturnConfig, SaturnMachine, SaturnPadMode, SaturnRegion, SaturnVideoOptions,
};
#[cfg(feature = "sys-sms")]
use wasmulator_sms::{SmsConfig, SmsFmMode, SmsMachine, SmsProfile, SmsVideoOptions};
#[cfg(feature = "sys-snes")]
use wasmulator_snes::{
    compute_snes_checksum, SnesConfig, SnesDeinterlaceMode, SnesMachine, SnesRegion,
    SnesVideoOptions,
};
#[cfg(feature = "sys-vb")]
use wasmulator_vb::{VbConfig, VbEyeSelect, VbMachine, VbStereoMode};
#[cfg(feature = "sys-ws")]
use wasmulator_ws::{WsConfig, WsMachine, WsModel, WsMonoPalette, WsOrientation};
#[cfg(feature = "sys-x68k")]
use wasmulator_x68k::{X68kConfig, X68kMachine, X68kProfile, X68kVideoOptions, X68K_SRAM_BYTES};

use crate::error::CliError;

#[allow(dead_code)]
pub(crate) mod msx_media_slots {
    pub const CART_A: u8 = 0;
    pub const CART_B: u8 = 1;
    pub const FLOPPY_A: u8 = 2;
    pub const FLOPPY_B: u8 = 3;
    pub const CASSETTE: u8 = 4;
}

#[allow(dead_code)]
pub(crate) mod snes_media_slots {
    pub const CARTRIDGE: u8 = 0;
    pub const BATTERY_SRAM: u8 = 1;
}

#[allow(dead_code)]
pub(crate) mod snes_firmware_ids {
    pub const DSP1: &str = "snes-dsp1";
    pub const DSP1B: &str = "snes-dsp1b";
    pub const DSP2: &str = "snes-dsp2";
    pub const DSP3: &str = "snes-dsp3";
    pub const DSP4: &str = "snes-dsp4";
}

const FIRMWARE_ALIAS_DSP_LLE: &str = "snes-dsp-lle";

#[allow(dead_code)]
pub(crate) mod nds_media_slots {
    pub const GAME_CARD: u8 = 0;
    pub const SAVE_BACKUP: u8 = 1;
}

#[allow(dead_code)]
pub(crate) mod nds_firmware_ids {
    pub const BIOS7: &str = "nds-bios7";
    pub const BIOS9: &str = "nds-bios9";
    pub const FIRMWARE: &str = "nds-firmware";
}

#[allow(dead_code)]
pub(crate) mod psp_media_slots {
    pub const UMD_DISC: u8 = 0;
    pub const MEMORY_STICK: u8 = 1;
}

#[allow(dead_code)]
pub(crate) mod psp_firmware_ids {
    pub const FONT: &str = "psp-font";
}

#[allow(dead_code)]
pub(crate) mod gba_media_slots {
    pub const CARTRIDGE: u8 = 0;
    pub const SAVE: u8 = 1;
}

#[allow(dead_code)]
pub(crate) mod gba_firmware_ids {
    pub const BIOS: &str = "gba-bios";
}

#[allow(dead_code)]
pub(crate) mod gb_media_slots {
    pub const CARTRIDGE: u8 = 0;
    pub const SAVE_RAM: u8 = 1;
}

#[allow(dead_code)]
pub(crate) mod gb_firmware_ids {
    pub const GB_BOOT: &str = "gb-boot";
    pub const GBC_BOOT: &str = "gbc-boot";
}

#[allow(dead_code)]
pub(crate) mod psx_media_slots {
    pub const DISC: u8 = 0;
    pub const MC0: u8 = 1;
    pub const MC1: u8 = 2;
}

#[allow(dead_code)]
pub(crate) mod psx_firmware_ids {
    pub const BIOS: &str = "psx-bios";
}

#[allow(dead_code)]
pub(crate) mod pce_media_slots {
    pub const HUCARD: u8 = 0;
    pub const CDROM_DISC: u8 = 1;
    pub const BRAM: u8 = 2;
}

#[allow(dead_code)]
pub(crate) mod pce_firmware_ids {
    pub const PCE_SYSCARD: &str = "pce-syscard";
}

#[allow(dead_code)]
pub(crate) mod pc88_media_slots {
    pub const DRIVE_1: u8 = 0;
    pub const DRIVE_2: u8 = 1;
    pub const CASSETTE: u8 = 2;
}

#[allow(dead_code)]
pub(crate) mod pc88_firmware_ids {
    pub const N88: &str = "pc88-n88";
    pub const N88_0: &str = "pc88-n88-0";
    pub const N88_1: &str = "pc88-n88-1";
    pub const N88_2: &str = "pc88-n88-2";
    pub const N88_3: &str = "pc88-n88-3";
    pub const N80: &str = "pc88-n80";
    pub const DISK: &str = "pc88-disk";
    pub const KANJI: &str = "pc88-kanji";
    pub const KANJI2: &str = "pc88-kanji2";
}

#[allow(dead_code)]
pub(crate) mod md_media_slots {
    pub const CARTRIDGE: u8 = 0;
    pub const SAVE: u8 = 1;
}

#[allow(dead_code)]
pub(crate) mod sms_media_slots {
    pub const CARTRIDGE: u8 = 0;
    pub const SAVE: u8 = 1;
}

#[allow(dead_code)]
pub(crate) mod sms_firmware_ids {
    pub const SMS_BIOS: &str = "sms-bios";
    pub const GG_BIOS: &str = "gg-bios";
}

#[allow(dead_code)]
pub(crate) mod x68k_media_slots {
    pub const FDD0: u8 = 0;
    pub const FDD1: u8 = 1;
    pub const HDD0: u8 = 2;
}

#[allow(dead_code)]
pub(crate) mod x68k_firmware_ids {
    pub const IPL: &str = "x68k-ipl";
    pub const CGROM: &str = "x68k-cgrom";
    pub const SCSI: &str = "x68k-scsi";
}

#[allow(dead_code)]
pub(crate) mod pc98_media_slots {
    pub const FDD0: u8 = 0;
    pub const FDD1: u8 = 1;
    pub const HDD0: u8 = 2;
    pub const CDROM: u8 = 3;
}

#[allow(dead_code)]
pub(crate) mod pc98_firmware_ids {
    pub const BIOS: &str = "pc98-bios";
    pub const FONT: &str = "pc98-font";
    pub const SOUND: &str = "pc98-sound";
    pub const ITF: &str = "pc98-itf";
}

#[allow(dead_code)]
pub(crate) mod n64_media_slots {
    pub const CARTRIDGE: u8 = 0;
    pub const SAVE: u8 = 1;
    pub const MEMPAK1: u8 = 2;
    pub const MEMPAK2: u8 = 3;
    pub const MEMPAK3: u8 = 4;
    pub const MEMPAK4: u8 = 5;
}

#[allow(dead_code)]
pub(crate) mod dc_media_slots {
    pub const DISC: u8 = 0;
    pub const VMU_A1: u8 = 1;
    pub const VMU_B1: u8 = 2;
    pub const VMU_C1: u8 = 3;
    pub const VMU_D1: u8 = 4;
}

#[allow(dead_code)]
pub(crate) mod dc_firmware_ids {
    pub const BIOS: &str = "dc-bios";
    pub const FLASH: &str = "dc-flash";
}

#[allow(dead_code)]
pub(crate) mod saturn_media_slots {
    pub const DISC: u8 = 0;
    pub const BUP_INTERNAL: u8 = 1;
    pub const BUP_CART: u8 = 2;
}

#[allow(dead_code)]
pub(crate) mod saturn_firmware_ids {
    pub const BIOS: &str = "saturn-bios";
}

#[allow(dead_code)]
pub(crate) mod sega32x_media_slots {
    pub const CARTRIDGE: u8 = 0;
    pub const SAVE: u8 = 1;
}

#[allow(dead_code)]
pub(crate) mod sega32x_firmware_ids {
    pub const BOOT_G: &str = "32x-g";
    pub const BOOT_M: &str = "32x-m";
    pub const BOOT_S: &str = "32x-s";
}

#[allow(dead_code)]
pub(crate) mod neogeo_media_slots {
    pub const CART: u8 = 0;
    pub const MEMCARD: u8 = 1;
    pub const NVRAM: u8 = 2;
}

#[allow(dead_code)]
pub(crate) mod neogeo_firmware_ids {
    pub const BIOS: &str = "neogeo-bios";
}

#[allow(dead_code)]
pub(crate) mod cps_media_slots {
    pub const ROMSET: u8 = 0;
    pub const EEPROM: u8 = 1;
}

#[allow(dead_code)]
pub(crate) mod ws_media_slots {
    pub const CART: u8 = 0;
    pub const SRAM: u8 = 1;
}

#[allow(dead_code)]
pub(crate) mod ws_firmware_ids {
    pub const WS_BOOT: &str = "ws-boot";
}

#[allow(dead_code)]
pub(crate) mod ngp_media_slots {
    pub const CART: u8 = 0;
    pub const FLASH: u8 = 1;
}

#[allow(dead_code)]
pub(crate) mod ngp_firmware_ids {
    pub const NGP_BIOS: &str = "ngp-bios";
}

#[allow(dead_code)]
pub(crate) mod vb_media_slots {
    pub const CART: u8 = 0;
    pub const SRAM: u8 = 1;
}

#[allow(dead_code)]
pub(crate) mod dos_media_slots {
    pub const FDD_A: u8 = 0;
    pub const FDD_B: u8 = 1;
    pub const HDD_C: u8 = 2;
    pub const CDROM: u8 = 3;
    pub const EXEC: u8 = 4;
}

#[allow(dead_code)]
pub(crate) mod dos_firmware_ids {
    pub const BIOS: &str = "dos-bios";
    pub const VGABIOS: &str = "dos-vgabios";
}

#[allow(dead_code)]
pub(crate) mod fmtowns_media_slots {
    pub const CDROM: u8 = 0;
    pub const FDD0: u8 = 1;
    pub const FDD1: u8 = 2;
    pub const HDD0: u8 = 3;
    pub const CMOS: u8 = 4;
}

#[allow(dead_code)]
pub(crate) mod fmtowns_firmware_ids {
    pub const SYS: &str = "fmtowns-sys";
    pub const DOS: &str = "fmtowns-dos";
    pub const F20: &str = "fmtowns-f20";
    pub const FNT: &str = "fmtowns-fnt";
}

#[allow(dead_code)]
pub(crate) mod mcd_media_slots {
    pub const DISC: u8 = 0;
    pub const BRAM_INTERNAL: u8 = 1;
    pub const BRAM_CART: u8 = 2;
}

#[allow(dead_code)]
pub(crate) mod mcd_firmware_ids {
    pub const BIOS_JP: &str = "mcd-bios-jp";
    pub const BIOS_US: &str = "mcd-bios-us";
    pub const BIOS_EU: &str = "mcd-bios-eu";
}

#[allow(dead_code)]
pub(crate) mod c64_media_slots {
    pub const CARTRIDGE: u8 = 0;
    pub const DISK8: u8 = 1;
    pub const TAPE: u8 = 2;
    pub const PRG: u8 = 3;
    pub const EASYFLASH: u8 = 4;
}

#[allow(dead_code)]
pub(crate) mod c64_firmware_ids {
    pub const KERNAL: &str = "c64-kernal";
    pub const BASIC: &str = "c64-basic";
    pub const CHARGEN: &str = "c64-chargen";
    pub const DRIVE_1541: &str = "c64-1541";
}

#[allow(dead_code)]
pub(crate) mod amiga_media_slots {
    pub const DF0: u8 = 0;
    pub const DF1: u8 = 1;
    pub const DF2: u8 = 2;
    pub const DF3: u8 = 3;
    pub const HDF0: u8 = 4;
}

#[allow(dead_code)]
pub(crate) mod amiga_firmware_ids {
    pub const KICKSTART: &str = "amiga-kickstart";
}

#[allow(dead_code)]
pub(crate) mod coleco_media_slots {
    pub const CARTRIDGE: u8 = 0;
    pub const SAVE: u8 = 1;
}

#[allow(dead_code)]
pub(crate) mod coleco_firmware_ids {
    pub const COLECO_BIOS: &str = "coleco-bios";
}

#[allow(dead_code)]
pub(crate) mod atari_media_slots {
    pub const CARTRIDGE: u8 = 0;
    pub const HSC_NVRAM: u8 = 1;
    pub const SAVEKEY_EEPROM: u8 = 2;
}

#[allow(dead_code)]
pub(crate) mod atari_firmware_ids {
    pub const A7800_BIOS: &str = "a7800-bios";
}

#[allow(dead_code)]
pub(crate) mod lynx_media_slots {
    pub const CART: u8 = 0;
    pub const EEPROM: u8 = 1;
}

#[allow(dead_code)]
pub(crate) mod lynx_firmware_ids {
    pub const LYNX_BOOT: &str = "lynx-boot";
}

#[cfg(any(
    feature = "sys-snes",
    feature = "sys-nds",
    feature = "sys-psp",
    feature = "sys-gba",
    feature = "sys-gb",
    feature = "sys-psx",
    feature = "sys-pce",
    feature = "sys-pc88",
    feature = "sys-sms",
    feature = "sys-x68k",
    feature = "sys-pc98",
    feature = "sys-dc",
    feature = "sys-saturn",
    feature = "sys-32x",
    feature = "sys-neogeo",
    feature = "sys-ws",
    feature = "sys-ngp",
    feature = "sys-dos",
    feature = "sys-fmtowns",
    feature = "sys-mcd",
    feature = "sys-c64",
    feature = "sys-amiga",
    feature = "sys-coleco",
    feature = "sys-atari",
    feature = "sys-lynx"
))]
const fn const_str_eq(a: &str, b: &str) -> bool {
    let ab = a.as_bytes();
    let bb = b.as_bytes();
    if ab.len() != bb.len() {
        return false;
    }
    let mut i = 0;
    while i < ab.len() {
        if ab[i] != bb[i] {
            return false;
        }
        i += 1;
    }
    true
}

#[cfg(feature = "sys-msx")]
const _: () = {
    use wasmulator_msx::profile::media_slots as upstream;
    assert!(msx_media_slots::CART_A == upstream::CART_A);
    assert!(msx_media_slots::CART_B == upstream::CART_B);
    assert!(msx_media_slots::FLOPPY_A == upstream::FLOPPY_A);
    assert!(msx_media_slots::FLOPPY_B == upstream::FLOPPY_B);
    assert!(msx_media_slots::CASSETTE == upstream::CASSETTE);
};

#[cfg(feature = "sys-snes")]
const _: () = {
    use wasmulator_snes::profile::{firmware_ids as fw, media_slots as slots};
    assert!(snes_media_slots::CARTRIDGE == slots::CARTRIDGE);
    assert!(snes_media_slots::BATTERY_SRAM == slots::BATTERY_SRAM);
    assert!(const_str_eq(snes_firmware_ids::DSP1, fw::DSP1));
    assert!(const_str_eq(snes_firmware_ids::DSP1B, fw::DSP1B));
    assert!(const_str_eq(snes_firmware_ids::DSP2, fw::DSP2));
    assert!(const_str_eq(snes_firmware_ids::DSP3, fw::DSP3));
    assert!(const_str_eq(snes_firmware_ids::DSP4, fw::DSP4));
    assert!(const_str_eq(
        FIRMWARE_ALIAS_DSP_LLE,
        wasmulator_snes::FIRMWARE_ALIAS_DSP_LLE
    ));
};

#[cfg(feature = "sys-nds")]
const _: () = {
    use wasmulator_nds::profile::{firmware_ids as fw, media_slots as slots};
    assert!(nds_media_slots::GAME_CARD == slots::GAME_CARD);
    assert!(nds_media_slots::SAVE_BACKUP == slots::SAVE_BACKUP);
    assert!(const_str_eq(nds_firmware_ids::BIOS7, fw::BIOS7));
    assert!(const_str_eq(nds_firmware_ids::BIOS9, fw::BIOS9));
    assert!(const_str_eq(nds_firmware_ids::FIRMWARE, fw::FIRMWARE));
};

#[cfg(feature = "sys-psp")]
const _: () = {
    use wasmulator_psp::profile::{firmware_ids as fw, media_slots as slots};
    assert!(psp_media_slots::UMD_DISC == slots::UMD_DISC);
    assert!(psp_media_slots::MEMORY_STICK == slots::MEMORY_STICK);
    assert!(const_str_eq(psp_firmware_ids::FONT, fw::FONT));
};

#[cfg(feature = "sys-gba")]
const _: () = {
    use wasmulator_gba::profile::{firmware_ids as fw, media_slots as slots};
    assert!(gba_media_slots::CARTRIDGE == slots::CARTRIDGE);
    assert!(gba_media_slots::SAVE == slots::SAVE);
    assert!(const_str_eq(gba_firmware_ids::BIOS, fw::BIOS));
};

#[cfg(feature = "sys-gb")]
const _: () = {
    use wasmulator_gb::profile::{firmware_ids as fw, media_slots as slots};
    assert!(gb_media_slots::CARTRIDGE == slots::CARTRIDGE);
    assert!(gb_media_slots::SAVE_RAM == slots::SAVE_RAM);
    assert!(const_str_eq(gb_firmware_ids::GB_BOOT, fw::GB_BOOT));
    assert!(const_str_eq(gb_firmware_ids::GBC_BOOT, fw::GBC_BOOT));
};

#[cfg(feature = "sys-psx")]
const _: () = {
    use wasmulator_psx::profile::{firmware_ids as fw, media_slots as slots};
    assert!(psx_media_slots::DISC == slots::DISC);
    assert!(psx_media_slots::MC0 == slots::MC0);
    assert!(psx_media_slots::MC1 == slots::MC1);
    assert!(const_str_eq(psx_firmware_ids::BIOS, fw::BIOS));
};

#[cfg(feature = "sys-pce")]
const _: () = {
    use wasmulator_pce::profile::{firmware_ids as fw, media_slots as slots};
    assert!(pce_media_slots::HUCARD == slots::HUCARD);
    assert!(pce_media_slots::CDROM_DISC == slots::CDROM_DISC);
    assert!(pce_media_slots::BRAM == slots::BRAM);
    assert!(const_str_eq(pce_firmware_ids::PCE_SYSCARD, fw::PCE_SYSCARD));
};

#[cfg(feature = "sys-pc88")]
const _: () = {
    use wasmulator_pc88::profile::{firmware_ids as fw, media_slots as slots};
    assert!(pc88_media_slots::DRIVE_1 == slots::DRIVE_1);
    assert!(pc88_media_slots::DRIVE_2 == slots::DRIVE_2);
    assert!(pc88_media_slots::CASSETTE == slots::CASSETTE);
    assert!(const_str_eq(pc88_firmware_ids::N88, fw::N88));
    assert!(const_str_eq(pc88_firmware_ids::N88_0, fw::N88_0));
    assert!(const_str_eq(pc88_firmware_ids::N88_1, fw::N88_1));
    assert!(const_str_eq(pc88_firmware_ids::N88_2, fw::N88_2));
    assert!(const_str_eq(pc88_firmware_ids::N88_3, fw::N88_3));
    assert!(const_str_eq(pc88_firmware_ids::DISK, fw::DISK));
    assert!(const_str_eq(pc88_firmware_ids::KANJI, fw::KANJI));
};

#[cfg(feature = "sys-md")]
const _: () = {
    use wasmulator_md::profile::media_slots as slots;
    assert!(md_media_slots::CARTRIDGE == slots::CARTRIDGE);
    assert!(md_media_slots::SAVE == slots::SAVE);
};

#[cfg(feature = "sys-sms")]
const _: () = {
    use wasmulator_sms::profile::{firmware_ids as fw, media_slots as slots};
    assert!(sms_media_slots::CARTRIDGE == slots::CARTRIDGE);
    assert!(sms_media_slots::SAVE == slots::SAVE);
    assert!(const_str_eq(sms_firmware_ids::SMS_BIOS, fw::SMS_BIOS));
    assert!(const_str_eq(sms_firmware_ids::GG_BIOS, fw::GG_BIOS));
};

#[cfg(feature = "sys-x68k")]
const _: () = {
    use wasmulator_x68k::{firmware_ids as fw, media_slots as slots};
    assert!(x68k_media_slots::FDD0 == slots::FDD0);
    assert!(x68k_media_slots::FDD1 == slots::FDD1);
    assert!(x68k_media_slots::HDD0 == slots::HDD0);
    assert!(const_str_eq(x68k_firmware_ids::IPL, fw::IPL));
    assert!(const_str_eq(x68k_firmware_ids::CGROM, fw::CGROM));
    assert!(const_str_eq(x68k_firmware_ids::SCSI, fw::SCSI));
};

#[cfg(feature = "sys-pc98")]
const _: () = {
    use wasmulator_pc98::profile::{firmware_ids as fw, media_slots as slots};
    assert!(pc98_media_slots::FDD0 == slots::FDD0);
    assert!(pc98_media_slots::FDD1 == slots::FDD1);
    assert!(pc98_media_slots::HDD0 == slots::HDD0);
    assert!(pc98_media_slots::CDROM == slots::CDROM);
    assert!(const_str_eq(pc98_firmware_ids::BIOS, fw::BIOS));
    assert!(const_str_eq(pc98_firmware_ids::FONT, fw::FONT));
    assert!(const_str_eq(pc98_firmware_ids::SOUND, fw::SOUND));
    assert!(const_str_eq(pc98_firmware_ids::ITF, fw::ITF));
};

#[cfg(feature = "sys-n64")]
const _: () = {
    use wasmulator_n64::media_slots as slots;
    assert!(n64_media_slots::CARTRIDGE == slots::CARTRIDGE);
    assert!(n64_media_slots::SAVE == slots::SAVE);
    assert!(n64_media_slots::MEMPAK1 == slots::MEMPAK1);
    assert!(n64_media_slots::MEMPAK2 == slots::MEMPAK2);
    assert!(n64_media_slots::MEMPAK3 == slots::MEMPAK3);
    assert!(n64_media_slots::MEMPAK4 == slots::MEMPAK4);
};

#[cfg(feature = "sys-dc")]
const _: () = {
    use wasmulator_dc::{firmware_ids as fw, media_slots as slots};
    assert!(dc_media_slots::DISC == slots::DISC);
    assert!(dc_media_slots::VMU_A1 == slots::VMU_A1);
    assert!(dc_media_slots::VMU_B1 == slots::VMU_B1);
    assert!(dc_media_slots::VMU_C1 == slots::VMU_C1);
    assert!(dc_media_slots::VMU_D1 == slots::VMU_D1);
    assert!(const_str_eq(dc_firmware_ids::BIOS, fw::BIOS));
    assert!(const_str_eq(dc_firmware_ids::FLASH, fw::FLASH));
};

#[cfg(feature = "sys-saturn")]
const _: () = {
    use wasmulator_saturn::{firmware_ids as fw, media_slots as slots};
    assert!(saturn_media_slots::DISC == slots::DISC);
    assert!(saturn_media_slots::BUP_INTERNAL == slots::BUP_INTERNAL);
    assert!(saturn_media_slots::BUP_CART == slots::BUP_CART);
    assert!(const_str_eq(saturn_firmware_ids::BIOS, fw::BIOS));
};

#[cfg(feature = "sys-32x")]
const _: () = {
    use wasmulator_32x::{firmware_ids as fw, media_slots as slots};
    assert!(sega32x_media_slots::CARTRIDGE == slots::CARTRIDGE);
    assert!(sega32x_media_slots::SAVE == slots::SAVE);
    assert!(const_str_eq(sega32x_firmware_ids::BOOT_G, fw::BOOT_G));
    assert!(const_str_eq(sega32x_firmware_ids::BOOT_M, fw::BOOT_M));
    assert!(const_str_eq(sega32x_firmware_ids::BOOT_S, fw::BOOT_S));
};

#[cfg(feature = "sys-neogeo")]
const _: () = {
    use wasmulator_neogeo::{firmware_ids as fw, media_slots as slots};
    assert!(neogeo_media_slots::CART == slots::CART);
    assert!(neogeo_media_slots::MEMCARD == slots::MEMCARD);
    assert!(neogeo_media_slots::NVRAM == slots::NVRAM);
    assert!(const_str_eq(neogeo_firmware_ids::BIOS, fw::NEOGEO_BIOS));
};

#[cfg(feature = "sys-cps")]
const _: () = {
    use wasmulator_cps::media_slots as slots;
    assert!(cps_media_slots::ROMSET == slots::ROMSET);
    assert!(cps_media_slots::EEPROM == slots::EEPROM);
};

#[cfg(feature = "sys-ws")]
const _: () = {
    use wasmulator_ws::{firmware_ids as fw, media_slots as slots};
    assert!(ws_media_slots::CART == slots::CART);
    assert!(ws_media_slots::SRAM == slots::SRAM);
    assert!(const_str_eq(ws_firmware_ids::WS_BOOT, fw::WS_BOOT));
};

#[cfg(feature = "sys-ngp")]
const _: () = {
    use wasmulator_ngp::{firmware_ids as fw, media_slots as slots};
    assert!(ngp_media_slots::CART == slots::CART);
    assert!(ngp_media_slots::FLASH == slots::FLASH);
    assert!(const_str_eq(ngp_firmware_ids::NGP_BIOS, fw::NGP_BIOS));
};

#[cfg(feature = "sys-vb")]
const _: () = {
    use wasmulator_vb::media_slots as slots;
    assert!(vb_media_slots::CART == slots::CART);
    assert!(vb_media_slots::SRAM == slots::SRAM);
};

#[cfg(feature = "sys-dos")]
const _: () = {
    use wasmulator_dos::{firmware_ids as fw, media_slots as slots};
    assert!(dos_media_slots::FDD_A == slots::FDD_A);
    assert!(dos_media_slots::FDD_B == slots::FDD_B);
    assert!(dos_media_slots::HDD_C == slots::HDD_C);
    assert!(dos_media_slots::CDROM == slots::CDROM);
    assert!(dos_media_slots::EXEC == slots::EXEC);
    assert!(const_str_eq(dos_firmware_ids::BIOS, fw::BIOS));
    assert!(const_str_eq(dos_firmware_ids::VGABIOS, fw::VGABIOS));
};

#[cfg(feature = "sys-fmtowns")]
const _: () = {
    use wasmulator_fmtowns::{firmware_ids as fw, media_slots as slots};
    assert!(fmtowns_media_slots::CDROM == slots::CDROM);
    assert!(fmtowns_media_slots::FDD0 == slots::FDD0);
    assert!(fmtowns_media_slots::FDD1 == slots::FDD1);
    assert!(fmtowns_media_slots::HDD0 == slots::HDD0);
    assert!(fmtowns_media_slots::CMOS == slots::CMOS);
    assert!(const_str_eq(fmtowns_firmware_ids::SYS, fw::SYS));
    assert!(const_str_eq(fmtowns_firmware_ids::DOS, fw::DOS));
    assert!(const_str_eq(fmtowns_firmware_ids::F20, fw::F20));
    assert!(const_str_eq(fmtowns_firmware_ids::FNT, fw::FNT));
};

#[cfg(feature = "sys-mcd")]
const _: () = {
    use wasmulator_mcd::{firmware_ids as fw, media_slots as slots};
    assert!(mcd_media_slots::DISC == slots::DISC);
    assert!(mcd_media_slots::BRAM_INTERNAL == slots::BRAM_INTERNAL);
    assert!(mcd_media_slots::BRAM_CART == slots::BRAM_CART);
    assert!(const_str_eq(mcd_firmware_ids::BIOS_JP, fw::BIOS_JP));
    assert!(const_str_eq(mcd_firmware_ids::BIOS_US, fw::BIOS_US));
    assert!(const_str_eq(mcd_firmware_ids::BIOS_EU, fw::BIOS_EU));
};

#[cfg(feature = "sys-c64")]
const _: () = {
    use wasmulator_c64::{firmware_ids as fw, media_slots as slots};
    assert!(c64_media_slots::CARTRIDGE == slots::CARTRIDGE);
    assert!(c64_media_slots::DISK8 == slots::DISK8);
    assert!(c64_media_slots::TAPE == slots::TAPE);
    assert!(c64_media_slots::PRG == slots::PRG);
    assert!(c64_media_slots::EASYFLASH == slots::EASYFLASH);
    assert!(const_str_eq(c64_firmware_ids::KERNAL, fw::KERNAL));
    assert!(const_str_eq(c64_firmware_ids::BASIC, fw::BASIC));
    assert!(const_str_eq(c64_firmware_ids::CHARGEN, fw::CHARGEN));
    assert!(const_str_eq(c64_firmware_ids::DRIVE_1541, fw::DRIVE_1541));
};

#[cfg(feature = "sys-amiga")]
const _: () = {
    use wasmulator_amiga::{firmware_ids as fw, media_slots as slots};
    assert!(amiga_media_slots::DF0 == slots::DF0);
    assert!(amiga_media_slots::DF1 == slots::DF1);
    assert!(amiga_media_slots::DF2 == slots::DF2);
    assert!(amiga_media_slots::DF3 == slots::DF3);
    assert!(amiga_media_slots::HDF0 == slots::HDF0);
    assert!(const_str_eq(amiga_firmware_ids::KICKSTART, fw::KICKSTART));
};

#[cfg(feature = "sys-coleco")]
const _: () = {
    use wasmulator_coleco::{firmware_ids as fw, media_slots as slots};
    assert!(coleco_media_slots::CARTRIDGE == slots::CARTRIDGE);
    assert!(coleco_media_slots::SAVE == slots::SAVE);
    assert!(const_str_eq(
        coleco_firmware_ids::COLECO_BIOS,
        fw::COLECO_BIOS
    ));
};

#[cfg(feature = "sys-atari")]
const _: () = {
    use wasmulator_atari::{firmware_ids as fw, media_slots as slots};
    assert!(atari_media_slots::CARTRIDGE == slots::CARTRIDGE);
    assert!(atari_media_slots::HSC_NVRAM == slots::HSC_NVRAM);
    assert!(atari_media_slots::SAVEKEY_EEPROM == slots::SAVEKEY_EEPROM);
    assert!(const_str_eq(atari_firmware_ids::A7800_BIOS, fw::A7800_BIOS));
};

#[cfg(feature = "sys-lynx")]
const _: () = {
    use wasmulator_lynx::{firmware_ids as fw, media_slots as slots};
    assert!(lynx_media_slots::CART == slots::CART);
    assert!(lynx_media_slots::EEPROM == slots::EEPROM);
    assert!(const_str_eq(lynx_firmware_ids::LYNX_BOOT, fw::LYNX_BOOT));
};

/// Thin CLI wrapper around [`DosMachine`] exposing [`Machine::inspector`] for GDB/TUI/REPL
/// without modifying `crates/systems/sys-dos`.
#[cfg(feature = "sys-dos")]
pub struct DosCliMachine(pub DosMachine);

#[cfg(feature = "sys-dos")]
impl std::ops::Deref for DosCliMachine {
    type Target = DosMachine;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

#[cfg(feature = "sys-dos")]
impl std::ops::DerefMut for DosCliMachine {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

#[cfg(feature = "sys-dos")]
impl Machine for DosCliMachine {
    fn descriptor(&self) -> &'static wasmulator_core_api::SystemDescriptor {
        self.0.descriptor()
    }
    fn reset(&mut self, kind: ResetKind) {
        self.0.reset(kind);
    }
    fn run_frame(
        &mut self,
        ctx: &mut wasmulator_core_api::FrameContext<'_>,
    ) -> Result<wasmulator_core_api::FrameStats, wasmulator_core_api::CoreError> {
        self.0.run_frame(ctx)
    }
    fn step_cycles(
        &mut self,
        cycles: u32,
        ctx: &mut wasmulator_core_api::FrameContext<'_>,
    ) -> Result<wasmulator_core_api::StepStats, wasmulator_core_api::CoreError> {
        self.0.step_cycles(cycles, ctx)
    }
    fn step_instruction(
        &mut self,
        ctx: &mut wasmulator_core_api::FrameContext<'_>,
        probe: Option<&mut dyn wasmulator_core_api::DebugProbe>,
    ) -> Result<wasmulator_core_api::StepStats, wasmulator_core_api::CoreError> {
        self.0.step_instruction(ctx, probe)
    }
    fn mount_media(
        &mut self,
        slot_id: u8,
        storage: Box<dyn BlockStorage>,
    ) -> Result<(), wasmulator_core_api::CoreError> {
        self.0.mount_media(slot_id, storage)
    }
    fn eject_media(&mut self, slot_id: u8) -> Result<(), wasmulator_core_api::CoreError> {
        self.0.eject_media(slot_id)
    }
    fn mount_firmware(
        &mut self,
        slot_id: &str,
        data: Vec<u8>,
    ) -> Result<(), wasmulator_core_api::CoreError> {
        self.0.mount_firmware(slot_id, data)
    }
    fn save_state(
        &self,
        writer: &mut wasmulator_core_api::SaveStateWriter,
    ) -> Result<(), wasmulator_core_api::CoreError> {
        self.0.save_state(writer)
    }
    fn load_state(
        &mut self,
        reader: &mut wasmulator_core_api::SaveStateReader,
    ) -> Result<(), wasmulator_core_api::CoreError> {
        self.0.load_state(reader)
    }
    fn take_dirty_pages(&mut self, out_bitset: &mut [u64]) {
        self.0.take_dirty_pages(out_bitset);
    }
    fn sync_cheats(&mut self, cheats: &wasmulator_core_api::CheatTable) {
        self.0.sync_cheats(cheats);
    }
    fn flush_persistent_storage(&mut self) -> Result<(), wasmulator_core_api::CoreError> {
        self.0.flush_persistent_storage()
    }
    fn media_fingerprint(&self) -> [u8; 32] {
        self.0.media_fingerprint()
    }
    fn inspector(&mut self) -> Option<&mut dyn wasmulator_core_api::DebugInspector> {
        Some(&mut self.0)
    }
}

/// Safely downcasts any [`CliMachine`] (`DosCliMachine` or raw `DosMachine`) to `&DosMachine`.
#[cfg(feature = "sys-dos")]
pub fn downcast_dos(machine: &dyn CliMachine) -> Option<&DosMachine> {
    if let Some(wrapped) = machine.as_any().downcast_ref::<DosCliMachine>() {
        Some(&wrapped.0)
    } else {
        machine.as_any().downcast_ref::<DosMachine>()
    }
}

/// Safely downcasts any [`CliMachine`] (`DosCliMachine` or raw `DosMachine`) to `&mut DosMachine`.
#[cfg(feature = "sys-dos")]
pub fn downcast_dos_mut(machine: &mut dyn CliMachine) -> Option<&mut DosMachine> {
    if machine.as_any().is::<DosCliMachine>() {
        machine
            .as_any_mut()
            .downcast_mut::<DosCliMachine>()
            .map(|w| &mut w.0)
    } else {
        machine.as_any_mut().downcast_mut::<DosMachine>()
    }
}

/// Thin CLI wrapper around [`FmTownsMachine`] exposing [`Machine::inspector`] for GDB/TUI/REPL
/// without modifying `crates/systems/sys-fmtowns`.
#[cfg(feature = "sys-fmtowns")]
pub struct FmTownsCliMachine(pub FmTownsMachine);

#[cfg(feature = "sys-fmtowns")]
impl std::ops::Deref for FmTownsCliMachine {
    type Target = FmTownsMachine;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

#[cfg(feature = "sys-fmtowns")]
impl std::ops::DerefMut for FmTownsCliMachine {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

#[cfg(feature = "sys-fmtowns")]
impl Machine for FmTownsCliMachine {
    fn descriptor(&self) -> &'static wasmulator_core_api::SystemDescriptor {
        self.0.descriptor()
    }
    fn reset(&mut self, kind: ResetKind) {
        self.0.reset(kind);
    }
    fn run_frame(
        &mut self,
        ctx: &mut wasmulator_core_api::FrameContext<'_>,
    ) -> Result<wasmulator_core_api::FrameStats, wasmulator_core_api::CoreError> {
        self.0.run_frame(ctx)
    }
    fn step_cycles(
        &mut self,
        cycles: u32,
        ctx: &mut wasmulator_core_api::FrameContext<'_>,
    ) -> Result<wasmulator_core_api::StepStats, wasmulator_core_api::CoreError> {
        self.0.step_cycles(cycles, ctx)
    }
    fn step_instruction(
        &mut self,
        ctx: &mut wasmulator_core_api::FrameContext<'_>,
        probe: Option<&mut dyn wasmulator_core_api::DebugProbe>,
    ) -> Result<wasmulator_core_api::StepStats, wasmulator_core_api::CoreError> {
        self.0.step_instruction(ctx, probe)
    }
    fn mount_media(
        &mut self,
        slot_id: u8,
        storage: Box<dyn BlockStorage>,
    ) -> Result<(), wasmulator_core_api::CoreError> {
        self.0.mount_media(slot_id, storage)
    }
    fn eject_media(&mut self, slot_id: u8) -> Result<(), wasmulator_core_api::CoreError> {
        self.0.eject_media(slot_id)
    }
    fn mount_firmware(
        &mut self,
        slot_id: &str,
        data: Vec<u8>,
    ) -> Result<(), wasmulator_core_api::CoreError> {
        self.0.mount_firmware(slot_id, data)
    }
    fn save_state(
        &self,
        writer: &mut wasmulator_core_api::SaveStateWriter,
    ) -> Result<(), wasmulator_core_api::CoreError> {
        self.0.save_state(writer)
    }
    fn load_state(
        &mut self,
        reader: &mut wasmulator_core_api::SaveStateReader,
    ) -> Result<(), wasmulator_core_api::CoreError> {
        self.0.load_state(reader)
    }
    fn take_dirty_pages(&mut self, out_bitset: &mut [u64]) {
        self.0.take_dirty_pages(out_bitset);
    }
    fn sync_cheats(&mut self, cheats: &wasmulator_core_api::CheatTable) {
        self.0.sync_cheats(cheats);
    }
    fn flush_persistent_storage(&mut self) -> Result<(), wasmulator_core_api::CoreError> {
        self.0.flush_persistent_storage()
    }
    fn media_fingerprint(&self) -> [u8; 32] {
        self.0.media_fingerprint()
    }
    fn inspector(&mut self) -> Option<&mut dyn wasmulator_core_api::DebugInspector> {
        Some(&mut self.0)
    }
}

/// Safely downcasts any [`CliMachine`] (`FmTownsCliMachine` or raw `FmTownsMachine`) to `&FmTownsMachine`.
#[cfg(feature = "sys-fmtowns")]
pub fn downcast_fmtowns(machine: &dyn CliMachine) -> Option<&FmTownsMachine> {
    if let Some(wrapped) = machine.as_any().downcast_ref::<FmTownsCliMachine>() {
        Some(&wrapped.0)
    } else {
        machine.as_any().downcast_ref::<FmTownsMachine>()
    }
}

/// Safely downcasts any [`CliMachine`] (`FmTownsCliMachine` or raw `FmTownsMachine`) to `&mut FmTownsMachine`.
#[cfg(feature = "sys-fmtowns")]
pub fn downcast_fmtowns_mut(machine: &mut dyn CliMachine) -> Option<&mut FmTownsMachine> {
    if machine.as_any().is::<FmTownsCliMachine>() {
        machine
            .as_any_mut()
            .downcast_mut::<FmTownsCliMachine>()
            .map(|w| &mut w.0)
    } else {
        machine.as_any_mut().downcast_mut::<FmTownsMachine>()
    }
}

#[cfg(not(all(
    feature = "sys-nes",
    feature = "sys-msx",
    feature = "sys-snes",
    feature = "sys-nds",
    feature = "sys-psp",
    feature = "sys-gba",
    feature = "sys-gb",
    feature = "sys-psx",
    feature = "sys-pce",
    feature = "sys-pc88",
    feature = "sys-md",
    feature = "sys-32x",
    feature = "sys-sms",
    feature = "sys-x68k",
    feature = "sys-pc98",
    feature = "sys-n64",
    feature = "sys-dc",
    feature = "sys-saturn",
    feature = "sys-neogeo",
    feature = "sys-cps",
    feature = "sys-ws",
    feature = "sys-ngp",
    feature = "sys-vb",
    feature = "sys-dos",
    feature = "sys-fmtowns",
    feature = "sys-mcd",
    feature = "sys-c64",
    feature = "sys-amiga",
    feature = "sys-coleco",
    feature = "sys-atari",
    feature = "sys-lynx"
)))]
fn disabled_system_error(system: SystemId, feature: &str) -> CliError {
    CliError::UnsupportedSystem(format!(
        "system '{system}' is not enabled in this CLI build (recompile with `--features {feature}` or `--features all-systems`)"
    ))
}

/// Canonical comma-separated list of valid MSX MegaROM mapper slugs for CLI/manifest errors.
pub const MSX_MAPPER_SLUGS: &str = "plain, konami, konamiscc, konamisccplus, ascii8, ascii16, rtype, crossblaim, linear, superloderunner, gamemaster2, msxdos2";

/// Parses an MSX `--mapper <slug>` override using [`MapperKind::from_slug`].
#[cfg(feature = "sys-msx")]
pub fn parse_msx_mapper(raw: &str) -> Result<MapperKind, CliError> {
    MapperKind::from_slug(raw).ok_or_else(|| {
        CliError::InvalidArgument(format!(
            "unknown MSX mapper '{raw}' (expected one of: {MSX_MAPPER_SLUGS})"
        ))
    })
}

/// Parses one or more N64 `--n64-pak` specifications into the 4 controller port accessory slots.
///
/// Each entry may be a Port 1 shorthand (`<kind>`) or an explicit 1-based port assignment
/// (`<port>=<kind>`, `port` in `1..=4`), where `<kind>` is `mempak`, `rumble`, or `none`.
/// Comma-separated entries inside a single flag are also accepted (e.g. `1=rumble,2=none`).
#[cfg(feature = "sys-n64")]
pub fn parse_n64_pak_specs(specs: &[String]) -> Result<[N64PakKind; 4], CliError> {
    let mut paks = [N64PakKind::Mempak; 4];
    for raw_spec in specs {
        let trimmed_spec = raw_spec.trim();
        if trimmed_spec.is_empty() {
            return Err(CliError::InvalidArgument(String::from(
                "empty --n64-pak value (expected `<kind>` or `<1..=4>=<kind>` where kind is mempak, rumble, or none)",
            )));
        }
        for part in trimmed_spec.split(',') {
            let item = part.trim();
            if item.is_empty() {
                return Err(CliError::InvalidArgument(format!(
                    "empty entry in --n64-pak '{raw_spec}' (expected `<kind>` or `<1..=4>=<kind>`)"
                )));
            }
            let (port_idx, kind_raw) = if let Some((port_str, kind_str)) = item.split_once('=') {
                let port: u8 = port_str.trim().parse().map_err(|_| {
                    CliError::InvalidArgument(format!(
                        "invalid N64 controller port '{}' in '--n64-pak {item}' (expected 1..=4)",
                        port_str.trim()
                    ))
                })?;
                if !(1..=4).contains(&port) {
                    return Err(CliError::InvalidArgument(format!(
                        "invalid N64 controller port '{port}' in '--n64-pak {item}' (expected 1..=4)"
                    )));
                }
                ((port - 1) as usize, kind_str.trim())
            } else {
                (0usize, item)
            };
            let kind = match kind_raw.to_ascii_lowercase().as_str() {
                "mempak" | "cpak" | "controller-pak" => N64PakKind::Mempak,
                "rumble" | "rumble-pak" => N64PakKind::Rumble,
                "none" | "empty" => N64PakKind::None,
                _ => {
                    return Err(CliError::InvalidArgument(format!(
                        "unknown N64 controller pak '{kind_raw}' (expected one of: mempak, rumble, none)"
                    )));
                }
            };
            paks[port_idx] = kind;
        }
    }
    Ok(paks)
}

/// Parses one or more Dreamcast `--dc-maple` specifications into the 4 Maple port sub-slots.
///
/// Each entry may be a Port 1 shorthand (`<kind>`) or an explicit 1-based port assignment
/// (`<port>=<kind>`, `port` in `1..=4`), where `<kind>` is `vmu+rumble` (`vmu-rumble`),
/// `vmu` (`vmu-only`), `rumble` (`rumble-only`), or `none`.
/// Comma-separated entries inside a single flag are also accepted (e.g. `1=vmu+rumble,2=vmu`).
#[cfg(feature = "sys-dc")]
pub fn parse_dc_maple_specs(specs: &[String]) -> Result<[DcMapleSlotKind; 4], CliError> {
    let mut ports = [DcMapleSlotKind::VmuRumble; 4];
    for raw_spec in specs {
        let trimmed_spec = raw_spec.trim();
        if trimmed_spec.is_empty() {
            return Err(CliError::InvalidArgument(String::from(
                "empty --dc-maple value (expected `<kind>` or `<1..=4>=<kind>` where kind is vmu+rumble, vmu, rumble, or none)",
            )));
        }
        for part in trimmed_spec.split(',') {
            let item = part.trim();
            if item.is_empty() {
                return Err(CliError::InvalidArgument(format!(
                    "empty entry in --dc-maple '{raw_spec}' (expected `<kind>` or `<1..=4>=<kind>`)"
                )));
            }
            let (port_idx, kind_raw) = if let Some((port_str, kind_str)) = item.split_once('=') {
                let port: u8 = port_str.trim().parse().map_err(|_| {
                    CliError::InvalidArgument(format!(
                        "invalid Dreamcast Maple port '{}' in '--dc-maple {item}' (expected 1..=4)",
                        port_str.trim()
                    ))
                })?;
                if !(1..=4).contains(&port) {
                    return Err(CliError::InvalidArgument(format!(
                        "invalid Dreamcast Maple port '{port}' in '--dc-maple {item}' (expected 1..=4)"
                    )));
                }
                ((port - 1) as usize, kind_str.trim())
            } else {
                (0usize, item)
            };
            let kind = match kind_raw.to_ascii_lowercase().as_str() {
                "vmu+rumble" | "vmu-rumble" | "vmu_rumble" | "both" => DcMapleSlotKind::VmuRumble,
                "vmu" | "vmu-only" | "vmu_only" => DcMapleSlotKind::VmuOnly,
                "rumble" | "rumble-only" | "rumble_only" | "purupuru" | "jumppack" => {
                    DcMapleSlotKind::RumbleOnly
                }
                "none" | "empty" => DcMapleSlotKind::None,
                _ => {
                    return Err(CliError::InvalidArgument(format!(
                        "unknown Dreamcast Maple slot '{kind_raw}' (expected one of: vmu+rumble, vmu, rumble, none)"
                    )));
                }
            };
            ports[port_idx] = kind;
        }
    }
    Ok(ports)
}

/// CLI-local [`Machine`] supertrait enabling safe downcasting to concrete system engines
/// (such as [`MsxMachine`] or [`SnesMachine`]) without modifying `wasmulator-core-api`.
pub trait CliMachine: Machine + Any {
    fn as_any(&self) -> &dyn Any;
    fn as_any_mut(&mut self) -> &mut dyn Any;
}

impl<T: Machine + Any> CliMachine for T {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// Threshold matching `docs/architecture/03-storage-and-savestate.md`:
/// media `<= 64 MiB` loads directly into RAM; `> 64 MiB` streams via `FileBlockStorage` + 64 KiB LRU.
pub const SMALL_MEDIA_RAM_THRESHOLD: u64 = 64 * 1024 * 1024;

/// Shared 0-copy OS file-backed [`BlockStorage`] and lazy-create growable save storage
/// provided by [`wasmulator_native_engine`].
pub use wasmulator_native_engine::{
    GrowableHostSaveStorage as GrowableFileBlockStorage, HostFileBlockStorage as FileBlockStorage,
};

/// Growable in-memory writable [`BlockStorage`] for non-mutating test-suite runs.
pub struct GrowableMemoryBlockStorage {
    data: Vec<u8>,
    dirty: bool,
}

impl GrowableMemoryBlockStorage {
    pub fn new(initial: Vec<u8>) -> Self {
        Self {
            data: initial,
            dirty: false,
        }
    }
}

impl BlockStorage for GrowableMemoryBlockStorage {
    fn len(&self) -> u64 {
        self.data.len() as u64
    }

    fn is_writable(&self) -> bool {
        true
    }

    fn read_at(&mut self, offset: u64, out: &mut [u8]) -> Result<usize, StorageError> {
        let total = self.data.len() as u64;
        if offset > total {
            return Err(StorageError::OutOfBounds {
                offset,
                len: out.len(),
                capacity: total,
            });
        }
        let start = offset as usize;
        let to_read = out.len().min(self.data.len() - start);
        out[..to_read].copy_from_slice(&self.data[start..start + to_read]);
        Ok(to_read)
    }

    fn write_at(&mut self, offset: u64, data: &[u8]) -> Result<usize, StorageError> {
        let start = usize::try_from(offset).map_err(|_| StorageError::OutOfBounds {
            offset,
            len: data.len(),
            capacity: self.data.len() as u64,
        })?;
        let end = start
            .checked_add(data.len())
            .ok_or(StorageError::OutOfBounds {
                offset,
                len: data.len(),
                capacity: self.data.len() as u64,
            })?;
        if end > self.data.len() {
            self.data.resize(end, 0);
        }
        self.data[start..end].copy_from_slice(data);
        if !data.is_empty() {
            self.dirty = true;
        }
        Ok(data.len())
    }

    fn truncate(&mut self, new_len: u64) -> Result<(), StorageError> {
        let target = usize::try_from(new_len).map_err(|_| StorageError::OutOfBounds {
            offset: new_len,
            len: 0,
            capacity: self.data.len() as u64,
        })?;
        if target != self.data.len() {
            self.data.resize(target, 0);
            self.dirty = true;
        }
        Ok(())
    }

    fn flush(&mut self) -> Result<(), StorageError> {
        self.dirty = false;
        Ok(())
    }

    fn is_dirty(&self) -> bool {
        self.dirty
    }
}

/// Opens a media path as a `Box<dyn BlockStorage>`, using RAM for `<= 64 MiB` and a
/// 64 KiB `LruBlockCache<FileBlockStorage>` for larger media (NDS/PSP).
pub fn open_media_storage(path: &Path) -> Result<Box<dyn BlockStorage>, CliError> {
    let meta = fs::metadata(path)?;
    if meta.len() <= SMALL_MEDIA_RAM_THRESHOLD {
        let bytes = fs::read(path)?;
        Ok(Box::new(MemoryBlockStorage::new_read_only(bytes)))
    } else {
        let file_storage = FileBlockStorage::open_read_only(path)?;
        Ok(Box::new(LruBlockCache::new(
            file_storage,
            DEFAULT_WASM_CACHE_BLOCKS * 4,
        )))
    }
}

/// Opens a media path with appropriate read/write permissions for a media slot.
///
/// - When `slot_writable && writable_file_backing`, opens `FileBlockStorage::open_read_write`
///   so writes flush back to disk via `Machine::flush_persistent_storage()`. If the OS denies
///   write access (e.g. a read-only file), falls back cleanly to a read-only RAM/file view.
/// - When `slot_writable && !writable_file_backing` (e.g. declarative `test-suite` runs), opens
///   an in-memory writable copy so shared test fixtures are never mutated on disk.
/// - When `!slot_writable`, opens read-only via [`open_media_storage`].
pub fn open_media_storage_for_slot(
    path: &Path,
    slot_writable: bool,
    writable_file_backing: bool,
) -> Result<Box<dyn BlockStorage>, CliError> {
    if !slot_writable {
        return open_media_storage(path);
    }
    if writable_file_backing {
        match FileBlockStorage::open_read_write(path) {
            Ok(fbs) => Ok(Box::new(fbs)),
            Err(err) if err.kind() == std::io::ErrorKind::PermissionDenied => {
                open_media_storage(path)
            }
            Err(err) => Err(err.into()),
        }
    } else {
        let meta = fs::metadata(path)?;
        if meta.len() <= SMALL_MEDIA_RAM_THRESHOLD {
            let bytes = fs::read(path)?;
            Ok(Box::new(MemoryBlockStorage::new_writable(bytes)))
        } else {
            open_media_storage(path)
        }
    }
}

/// Opens a growable save storage for Battery SRAM slots (e.g. SNES slot 1 `.srm`/`.sav`).
pub fn open_growable_save_storage(
    path: &Path,
    writable_file_backing: bool,
) -> Result<Box<dyn BlockStorage>, CliError> {
    open_sized_save_storage(path, writable_file_backing, 0, 0x00)
}

/// Opens a writable save file with a minimum logical capacity and blank fill byte (deferred on
/// disk until first dirty flush) for fixed-size slots such as Neo Geo MemCard/NVRAM & CPS EEPROM.
pub fn open_sized_save_storage(
    path: &Path,
    writable_file_backing: bool,
    default_len: u64,
    fill_byte: u8,
) -> Result<Box<dyn BlockStorage>, CliError> {
    if writable_file_backing {
        match GrowableFileBlockStorage::open_or_create_with_capacity(path, default_len, fill_byte) {
            Ok(store) => Ok(Box::new(store)),
            Err(err) if err.kind() == std::io::ErrorKind::PermissionDenied => {
                open_media_storage(path)
            }
            Err(err) => Err(err.into()),
        }
    } else {
        let mut initial = if path.exists() {
            fs::read(path)?
        } else {
            Vec::new()
        };
        if (initial.len() as u64) < default_len {
            initial.resize(default_len as usize, fill_byte);
        }
        Ok(Box::new(GrowableMemoryBlockStorage::new(initial)))
    }
}

/// Opens an existing PC-8801 floppy disk image (`.d88`/`.d77`/`.dsk`) with writable backing.
///
/// Verifies the image file exists first, then opens a growable file-backed store when
/// `writable_file_backing` is `true` so modified sectors and formatted `.d88` tracks flush back
/// to disk cleanly via `Machine::flush_persistent_storage()` (falling back to read-only if the OS
/// denies write access), or an in-memory writable copy during non-mutating `test-suite` runs.
pub fn open_pc88_disk_storage(
    path: &Path,
    writable_file_backing: bool,
) -> Result<Box<dyn BlockStorage>, CliError> {
    let _ = fs::metadata(path)?;
    if writable_file_backing {
        open_growable_save_storage(path, true)
    } else {
        let bytes = fs::read(path)?;
        Ok(Box::new(GrowableMemoryBlockStorage::new(bytes)))
    }
}

/// Opens an existing Sharp X68000 / X68030 floppy disk image (`.xdf`/`.dim`/`.d88`) with writable
/// backing (or in-memory writable copy during non-mutating `test-suite` runs).
pub fn open_x68k_disk_storage(
    path: &Path,
    writable_file_backing: bool,
) -> Result<Box<dyn BlockStorage>, CliError> {
    let _ = fs::metadata(path)?;
    open_media_storage_for_slot(path, true, writable_file_backing)
}

/// Opens a Sharp X68000 / X68030 SASI/SCSI HDD image (`.hdf`/`.hds`) strictly read-only via
/// `FileBlockStorage` (wrapped in a 64 KiB `LruBlockCache` for `> 64 MiB` drives) so the base
/// image is never duplicated in RAM and never mutated; `X68kMachine` wraps `HDD0` inside sparse
/// Copy-on-Write (`CowBlockStorage`).
pub fn open_x68k_hdd_storage(path: &Path) -> Result<Box<dyn BlockStorage>, CliError> {
    let fbs = FileBlockStorage::open_read_only(path)?;
    if fbs.len() > SMALL_MEDIA_RAM_THRESHOLD {
        Ok(Box::new(LruBlockCache::new(
            fbs,
            DEFAULT_WASM_CACHE_BLOCKS * 4,
        )))
    } else {
        Ok(Box::new(fbs))
    }
}

/// Resolves the target media slot ID for `--media <path>` on `system`, delegating to
/// [`wasmulator_native_engine::resolve_media_slot_for_path`].
pub fn resolve_primary_media_slot(system: SystemId, path: &Path) -> u8 {
    wasmulator_native_engine::resolve_media_slot_for_path(system, path)
}

/// Normalizes firmware slot names for `system` (MSX BIOS, SNES uPD77C25 DSP, and NDS BYO BIOS/Firmware aliases).
pub fn normalize_firmware_slot_id(system: SystemId, raw_slot: &str, path: &Path) -> String {
    let lowered = raw_slot.trim().to_ascii_lowercase();
    match system {
        SystemId::Msx => {
            if lowered == "bios" {
                let is_cbios = path
                    .file_name()
                    .and_then(|f| f.to_str())
                    .is_some_and(|name| name.to_ascii_lowercase().contains("cbios"));
                if is_cbios {
                    String::from("cbios_main")
                } else {
                    String::from("main")
                }
            } else {
                lowered
            }
        }
        SystemId::Snes => match lowered.as_str() {
            "dsp1" | "snes-dsp1" => String::from(snes_firmware_ids::DSP1),
            "dsp1b" | "snes-dsp1b" => String::from(snes_firmware_ids::DSP1B),
            "dsp2" | "snes-dsp2" => String::from(snes_firmware_ids::DSP2),
            "dsp3" | "snes-dsp3" => String::from(snes_firmware_ids::DSP3),
            "dsp4" | "snes-dsp4" => String::from(snes_firmware_ids::DSP4),
            "dsp-lle" | "dsp_lle" | "snes-dsp-lle" => String::from(FIRMWARE_ALIAS_DSP_LLE),
            s if s == "bios" || s.starts_with("firmware") => {
                let fname = path
                    .file_name()
                    .and_then(|f| f.to_str())
                    .unwrap_or("")
                    .to_ascii_lowercase();
                if fname.contains("dsp1b") {
                    String::from(snes_firmware_ids::DSP1B)
                } else if fname.contains("dsp1") {
                    String::from(snes_firmware_ids::DSP1)
                } else if fname.contains("dsp2") {
                    String::from(snes_firmware_ids::DSP2)
                } else if fname.contains("dsp3") {
                    String::from(snes_firmware_ids::DSP3)
                } else if fname.contains("dsp4") {
                    String::from(snes_firmware_ids::DSP4)
                } else {
                    String::from(FIRMWARE_ALIAS_DSP_LLE)
                }
            }
            _ => lowered,
        },
        SystemId::Nds => match lowered.as_str() {
            "bios7" | "nds-bios7" | "nds_bios7" | "arm7-bios" | "arm7_bios" => {
                String::from(nds_firmware_ids::BIOS7)
            }
            "bios9" | "nds-bios9" | "nds_bios9" | "arm9-bios" | "arm9_bios" => {
                String::from(nds_firmware_ids::BIOS9)
            }
            "firmware" | "nds-firmware" | "nds_firmware" | "fw" => {
                String::from(nds_firmware_ids::FIRMWARE)
            }
            s if s.starts_with("bios") || s.starts_with("firmware") => {
                let fname = path
                    .file_name()
                    .and_then(|f| f.to_str())
                    .unwrap_or("")
                    .to_ascii_lowercase();
                if fname.contains("bios7") || fname.contains("arm7") {
                    String::from(nds_firmware_ids::BIOS7)
                } else if fname.contains("bios9") || fname.contains("arm9") {
                    String::from(nds_firmware_ids::BIOS9)
                } else if fname.contains("firmware") || fname.contains("fw") {
                    String::from(nds_firmware_ids::FIRMWARE)
                } else if let Ok(meta) = fs::metadata(path) {
                    match meta.len() {
                        16_384 => String::from(nds_firmware_ids::BIOS7),
                        4_096 => String::from(nds_firmware_ids::BIOS9),
                        262_144 => String::from(nds_firmware_ids::FIRMWARE),
                        _ => lowered,
                    }
                } else {
                    lowered
                }
            }
            _ => lowered,
        },
        SystemId::Psp => match lowered.as_str() {
            "psp-font" | "psp_font" | "font" | "pgf" => String::from(psp_firmware_ids::FONT),
            s if s.starts_with("bios") || s.starts_with("firmware") => {
                String::from(psp_firmware_ids::FONT)
            }
            _ => lowered,
        },
        SystemId::Gba => match lowered.as_str() {
            "gba-bios" | "gba_bios" | "gbabios" | "gba" | "bios" => {
                String::from(gba_firmware_ids::BIOS)
            }
            s if s.starts_with("bios") || s.starts_with("firmware") => {
                String::from(gba_firmware_ids::BIOS)
            }
            _ => lowered,
        },
        SystemId::Gb => match lowered.as_str() {
            "gb-boot" | "gb_boot" | "dmg-boot" | "dmg_boot" | "dmg" => {
                String::from(gb_firmware_ids::GB_BOOT)
            }
            "gbc-boot" | "gbc_boot" | "cgb-boot" | "cgb_boot" | "gbc" | "cgb" => {
                String::from(gb_firmware_ids::GBC_BOOT)
            }
            s if s.starts_with("bios") || s.starts_with("firmware") => {
                let fname = path
                    .file_name()
                    .and_then(|f| f.to_str())
                    .unwrap_or("")
                    .to_ascii_lowercase();
                if fname.contains("gbc") || fname.contains("cgb") {
                    String::from(gb_firmware_ids::GBC_BOOT)
                } else if fname.contains("dmg") {
                    String::from(gb_firmware_ids::GB_BOOT)
                } else if let Ok(meta) = fs::metadata(path) {
                    match meta.len() {
                        2304 => String::from(gb_firmware_ids::GBC_BOOT),
                        256 => String::from(gb_firmware_ids::GB_BOOT),
                        _ => String::from(gb_firmware_ids::GB_BOOT),
                    }
                } else {
                    String::from(gb_firmware_ids::GB_BOOT)
                }
            }
            _ => lowered,
        },
        SystemId::Psx => match lowered.as_str() {
            "psx-bios" | "psx_bios" | "psxbios" | "psx" | "bios" => {
                String::from(psx_firmware_ids::BIOS)
            }
            s if s.starts_with("bios") || s.starts_with("firmware") => {
                String::from(psx_firmware_ids::BIOS)
            }
            _ => lowered,
        },
        SystemId::Pce => match lowered.as_str() {
            "pce-syscard" | "pce_syscard" | "syscard" | "sys-card" | "sys_card" | "pce-bios"
            | "pce_bios" | "bios" => String::from(pce_firmware_ids::PCE_SYSCARD),
            s if s.starts_with("bios") || s.starts_with("firmware") => {
                String::from(pce_firmware_ids::PCE_SYSCARD)
            }
            _ => lowered,
        },
        SystemId::Pc88 => match lowered.as_str() {
            "pc88-n88" | "pc88_n88" | "n88" | "n88rom" | "main" => {
                String::from(pc88_firmware_ids::N88)
            }
            "pc88-n88-0" | "pc88_n88_0" | "n88-0" | "n88_0" | "n880" | "4th" => {
                String::from(pc88_firmware_ids::N88_0)
            }
            "pc88-n88-1" | "pc88_n88_1" | "n88-1" | "n88_1" | "n881" => {
                String::from(pc88_firmware_ids::N88_1)
            }
            "pc88-n88-2" | "pc88_n88_2" | "n88-2" | "n88_2" | "n882" => {
                String::from(pc88_firmware_ids::N88_2)
            }
            "pc88-n88-3" | "pc88_n88_3" | "n88-3" | "n88_3" | "n883" => {
                String::from(pc88_firmware_ids::N88_3)
            }
            "pc88-n80" | "pc88_n80" | "n80" | "n80rom" => String::from(pc88_firmware_ids::N80),
            "pc88-disk" | "pc88_disk" | "disk" | "sub" | "diskrom" => {
                String::from(pc88_firmware_ids::DISK)
            }
            "pc88-kanji" | "pc88_kanji" | "kanji" | "kanji1" => {
                String::from(pc88_firmware_ids::KANJI)
            }
            "pc88-kanji2" | "pc88_kanji2" | "kanji2" => String::from(pc88_firmware_ids::KANJI2),
            s if s.starts_with("bios") || s.starts_with("firmware") => {
                let fname = path
                    .file_name()
                    .and_then(|f| f.to_str())
                    .unwrap_or("")
                    .to_ascii_lowercase();
                if fname.contains("kanji2") {
                    String::from(pc88_firmware_ids::KANJI2)
                } else if fname.contains("kanji") {
                    String::from(pc88_firmware_ids::KANJI)
                } else if fname.contains("n80") {
                    String::from(pc88_firmware_ids::N80)
                } else if fname.contains("disk") || fname.contains("sub") {
                    String::from(pc88_firmware_ids::DISK)
                } else if fname.contains("n88_0")
                    || fname.contains("n88-0")
                    || fname.contains("n880")
                    || fname.contains("4th")
                {
                    String::from(pc88_firmware_ids::N88_0)
                } else if fname.contains("n88_1")
                    || fname.contains("n88-1")
                    || fname.contains("n881")
                {
                    String::from(pc88_firmware_ids::N88_1)
                } else if fname.contains("n88_2")
                    || fname.contains("n88-2")
                    || fname.contains("n882")
                {
                    String::from(pc88_firmware_ids::N88_2)
                } else if fname.contains("n88_3")
                    || fname.contains("n88-3")
                    || fname.contains("n883")
                {
                    String::from(pc88_firmware_ids::N88_3)
                } else if let Ok(meta) = fs::metadata(path) {
                    match meta.len() {
                        2_048 => String::from(pc88_firmware_ids::DISK),
                        131_072 | 262_144 => String::from(pc88_firmware_ids::KANJI),
                        _ => String::from(pc88_firmware_ids::N88),
                    }
                } else {
                    String::from(pc88_firmware_ids::N88)
                }
            }
            _ => lowered,
        },
        SystemId::Sms => match lowered.as_str() {
            "sms-bios" | "sms_bios" | "smsbios" | "sms" => String::from(sms_firmware_ids::SMS_BIOS),
            "gg-bios" | "gg_bios" | "ggbios" | "gg" | "game-gear" | "gamegear" => {
                String::from(sms_firmware_ids::GG_BIOS)
            }
            s if s.starts_with("bios") || s.starts_with("firmware") => {
                let fname = path
                    .file_name()
                    .and_then(|f| f.to_str())
                    .unwrap_or("")
                    .to_ascii_lowercase();
                if fname.contains("gg") || fname.contains("gamegear") || fname.contains("game-gear")
                {
                    String::from(sms_firmware_ids::GG_BIOS)
                } else {
                    String::from(sms_firmware_ids::SMS_BIOS)
                }
            }
            _ => lowered,
        },
        SystemId::X68k => match lowered.as_str() {
            "x68k-ipl" | "x68k_ipl" | "ipl" | "iplrom" | "x68k-bios" | "x68k_bios" => {
                String::from(x68k_firmware_ids::IPL)
            }
            "x68k-cgrom" | "x68k_cgrom" | "cgrom" | "cg" | "font" => {
                String::from(x68k_firmware_ids::CGROM)
            }
            "x68k-scsi" | "x68k_scsi" | "scsi" | "scsirom" => String::from(x68k_firmware_ids::SCSI),
            s if s.starts_with("bios") || s.starts_with("firmware") => {
                let fname = path
                    .file_name()
                    .and_then(|f| f.to_str())
                    .unwrap_or("")
                    .to_ascii_lowercase();
                if fname.contains("cgrom") || fname.contains("cg.") || fname.contains("font") {
                    String::from(x68k_firmware_ids::CGROM)
                } else if fname.contains("scsi") {
                    String::from(x68k_firmware_ids::SCSI)
                } else if fname.contains("ipl") {
                    String::from(x68k_firmware_ids::IPL)
                } else if let Ok(meta) = fs::metadata(path) {
                    match meta.len() {
                        786_432 => String::from(x68k_firmware_ids::CGROM),
                        8_192 => String::from(x68k_firmware_ids::SCSI),
                        _ => String::from(x68k_firmware_ids::IPL),
                    }
                } else {
                    String::from(x68k_firmware_ids::IPL)
                }
            }
            _ => lowered,
        },
        SystemId::Pc98 => match lowered.as_str() {
            "pc98-bios" | "pc98_bios" | "biosrom" => String::from(pc98_firmware_ids::BIOS),
            "pc98-font" | "pc98_font" | "font" | "fontrom" | "kanji" => {
                String::from(pc98_firmware_ids::FONT)
            }
            "pc98-sound" | "pc98_sound" | "sound" | "soundrom" | "sound-bios" => {
                String::from(pc98_firmware_ids::SOUND)
            }
            "pc98-itf" | "pc98_itf" | "itf" | "itfrom" => String::from(pc98_firmware_ids::ITF),
            s if s.starts_with("bios") || s.starts_with("firmware") => {
                let fname = path
                    .file_name()
                    .and_then(|f| f.to_str())
                    .unwrap_or("")
                    .to_ascii_lowercase();
                if fname.contains("font") || fname.contains("kanji") {
                    String::from(pc98_firmware_ids::FONT)
                } else if fname.contains("sound") || fname.contains("snd") {
                    String::from(pc98_firmware_ids::SOUND)
                } else if fname.contains("itf") {
                    String::from(pc98_firmware_ids::ITF)
                } else if let Ok(meta) = fs::metadata(path) {
                    match meta.len() {
                        262_144 | 294_912 => String::from(pc98_firmware_ids::FONT),
                        16_384 => String::from(pc98_firmware_ids::SOUND),
                        32_768 => String::from(pc98_firmware_ids::ITF),
                        _ => String::from(pc98_firmware_ids::BIOS),
                    }
                } else {
                    String::from(pc98_firmware_ids::BIOS)
                }
            }
            _ => lowered,
        },
        SystemId::Dc => match lowered.as_str() {
            "dc-bios" | "dc_bios" | "dcbios" | "dc-boot" | "dc_boot" | "boot" => {
                String::from(dc_firmware_ids::BIOS)
            }
            "dc-flash" | "dc_flash" | "dcflash" | "flash" => String::from(dc_firmware_ids::FLASH),
            s if s.starts_with("bios") || s.starts_with("firmware") => {
                let fname = path
                    .file_name()
                    .and_then(|f| f.to_str())
                    .unwrap_or("")
                    .to_ascii_lowercase();
                if fname.contains("flash") {
                    String::from(dc_firmware_ids::FLASH)
                } else if let Ok(meta) = fs::metadata(path) {
                    match meta.len() {
                        131_072 => String::from(dc_firmware_ids::FLASH),
                        _ => String::from(dc_firmware_ids::BIOS),
                    }
                } else {
                    String::from(dc_firmware_ids::BIOS)
                }
            }
            _ => lowered,
        },
        SystemId::Saturn => match lowered.as_str() {
            "saturn-bios" | "saturn_bios" | "saturnbios" | "saturn-boot" | "boot" => {
                String::from(saturn_firmware_ids::BIOS)
            }
            s if s.starts_with("bios") || s.starts_with("firmware") => {
                String::from(saturn_firmware_ids::BIOS)
            }
            _ => lowered,
        },
        SystemId::Sega32x => match lowered.as_str() {
            "32x-g" | "32x_g" | "32xg" | "g" | "genesis" | "m68k" | "68k" => {
                String::from(sega32x_firmware_ids::BOOT_G)
            }
            "32x-m" | "32x_m" | "32xm" | "m" | "master" | "msh2" => {
                String::from(sega32x_firmware_ids::BOOT_M)
            }
            "32x-s" | "32x_s" | "32xs" | "s" | "slave" | "ssh2" => {
                String::from(sega32x_firmware_ids::BOOT_S)
            }
            s if s.starts_with("bios") || s.starts_with("firmware") => {
                let fname = path
                    .file_name()
                    .and_then(|f| f.to_str())
                    .unwrap_or("")
                    .to_ascii_lowercase();
                if fname.contains("_g") || fname.contains("-g") || fname.contains("68k") {
                    String::from(sega32x_firmware_ids::BOOT_G)
                } else if fname.contains("_m") || fname.contains("-m") || fname.contains("master") {
                    String::from(sega32x_firmware_ids::BOOT_M)
                } else if fname.contains("_s") || fname.contains("-s") || fname.contains("slave") {
                    String::from(sega32x_firmware_ids::BOOT_S)
                } else if let Ok(meta) = fs::metadata(path) {
                    match meta.len() {
                        256 => String::from(sega32x_firmware_ids::BOOT_G),
                        2_048 => String::from(sega32x_firmware_ids::BOOT_M),
                        1_024 => String::from(sega32x_firmware_ids::BOOT_S),
                        _ => String::from(sega32x_firmware_ids::BOOT_M),
                    }
                } else {
                    String::from(sega32x_firmware_ids::BOOT_M)
                }
            }
            _ => lowered,
        },
        SystemId::NeoGeo => match lowered.as_str() {
            "neogeo-bios" | "neogeo_bios" | "neogeobios" | "ng-bios" | "sp-s2" | "uni-bios"
            | "unibios" | "boot" => String::from(neogeo_firmware_ids::BIOS),
            s if s.starts_with("bios") || s.starts_with("firmware") => {
                String::from(neogeo_firmware_ids::BIOS)
            }
            _ => lowered,
        },
        SystemId::Ws => match lowered.as_str() {
            "ws-boot" | "ws_boot" | "wsboot" | "wsc-boot" | "wsc_boot" | "boot" | "bootrom" => {
                String::from(ws_firmware_ids::WS_BOOT)
            }
            s if s.starts_with("bios") || s.starts_with("firmware") => {
                String::from(ws_firmware_ids::WS_BOOT)
            }
            _ => lowered,
        },
        SystemId::Ngp => match lowered.as_str() {
            "ngp-bios" | "ngp_bios" | "ngpbios" | "ngpc-bios" | "ngpc_bios" | "boot"
            | "biosrom" => String::from(ngp_firmware_ids::NGP_BIOS),
            s if s.starts_with("bios") || s.starts_with("firmware") => {
                String::from(ngp_firmware_ids::NGP_BIOS)
            }
            _ => lowered,
        },
        SystemId::Dos => match lowered.as_str() {
            "dos-bios" | "dos_bios" | "pc-bios" | "pc_bios" | "biosrom" => {
                String::from(dos_firmware_ids::BIOS)
            }
            "dos-vgabios" | "dos_vgabios" | "vgabios" | "vga-bios" | "vga_bios" | "vga" => {
                String::from(dos_firmware_ids::VGABIOS)
            }
            s if s.starts_with("bios") || s.starts_with("firmware") => {
                let fname = path
                    .file_name()
                    .and_then(|f| f.to_str())
                    .unwrap_or("")
                    .to_ascii_lowercase();
                if fname.contains("vga") {
                    String::from(dos_firmware_ids::VGABIOS)
                } else if let Ok(meta) = fs::metadata(path) {
                    if meta.len() == 32_768 {
                        String::from(dos_firmware_ids::VGABIOS)
                    } else {
                        String::from(dos_firmware_ids::BIOS)
                    }
                } else {
                    String::from(dos_firmware_ids::BIOS)
                }
            }
            _ => lowered,
        },
        SystemId::FmTowns => match lowered.as_str() {
            "fmtowns-sys" | "fmtowns_sys" | "fmt_sys" | "sys" | "sysrom" => {
                String::from(fmtowns_firmware_ids::SYS)
            }
            "fmtowns-dos" | "fmtowns_dos" | "fmt_dos" | "dos" | "dosrom" => {
                String::from(fmtowns_firmware_ids::DOS)
            }
            "fmtowns-f20" | "fmtowns_f20" | "fmt_f20" | "f20" | "font20" => {
                String::from(fmtowns_firmware_ids::F20)
            }
            "fmtowns-fnt" | "fmtowns_fnt" | "fmt_fnt" | "fnt" | "font" | "font16" => {
                String::from(fmtowns_firmware_ids::FNT)
            }
            s if s.starts_with("bios") || s.starts_with("firmware") => {
                let fname = path
                    .file_name()
                    .and_then(|f| f.to_str())
                    .unwrap_or("")
                    .to_ascii_lowercase();
                if fname.contains("dos") {
                    String::from(fmtowns_firmware_ids::DOS)
                } else if fname.contains("f20") || fname.contains("20") {
                    String::from(fmtowns_firmware_ids::F20)
                } else if fname.contains("fnt") || fname.contains("font") {
                    String::from(fmtowns_firmware_ids::FNT)
                } else {
                    String::from(fmtowns_firmware_ids::SYS)
                }
            }
            _ => lowered,
        },
        SystemId::Mcd => match lowered.as_str() {
            "mcd-bios-jp" | "mcd_bios_jp" | "jp" | "jpn" | "bios-jp" | "bios_jp" => {
                String::from(mcd_firmware_ids::BIOS_JP)
            }
            "mcd-bios-us" | "mcd_bios_us" | "us" | "usa" | "bios-us" | "bios_us" => {
                String::from(mcd_firmware_ids::BIOS_US)
            }
            "mcd-bios-eu" | "mcd_bios_eu" | "eu" | "eur" | "pal" | "bios-eu" | "bios_eu" => {
                String::from(mcd_firmware_ids::BIOS_EU)
            }
            s if s.starts_with("bios") || s.starts_with("firmware") => {
                let fname = path
                    .file_name()
                    .and_then(|f| f.to_str())
                    .unwrap_or("")
                    .to_ascii_lowercase();
                if fname.contains("_jp")
                    || fname.contains("-jp")
                    || fname.contains("jpn")
                    || fname.contains("japan")
                {
                    String::from(mcd_firmware_ids::BIOS_JP)
                } else if fname.contains("_eu")
                    || fname.contains("-eu")
                    || fname.contains("eur")
                    || fname.contains("pal")
                {
                    String::from(mcd_firmware_ids::BIOS_EU)
                } else {
                    String::from(mcd_firmware_ids::BIOS_US)
                }
            }
            _ => lowered,
        },
        SystemId::C64 => match lowered.as_str() {
            "c64-kernal" | "c64_kernal" | "kernal" => String::from(c64_firmware_ids::KERNAL),
            "c64-basic" | "c64_basic" | "basic" => String::from(c64_firmware_ids::BASIC),
            "c64-chargen" | "c64_chargen" | "chargen" | "char" | "font" => {
                String::from(c64_firmware_ids::CHARGEN)
            }
            "c64-1541" | "c64_1541" | "1541" | "dos1541" | "drive" => {
                String::from(c64_firmware_ids::DRIVE_1541)
            }
            s if s.starts_with("bios") || s.starts_with("firmware") => {
                let fname = path
                    .file_name()
                    .and_then(|f| f.to_str())
                    .unwrap_or("")
                    .to_ascii_lowercase();
                if fname.contains("basic") {
                    String::from(c64_firmware_ids::BASIC)
                } else if fname.contains("chargen") || fname.contains("char") {
                    String::from(c64_firmware_ids::CHARGEN)
                } else if fname.contains("1541") {
                    String::from(c64_firmware_ids::DRIVE_1541)
                } else if let Ok(meta) = fs::metadata(path) {
                    match meta.len() {
                        4_096 => String::from(c64_firmware_ids::CHARGEN),
                        16_384 => String::from(c64_firmware_ids::DRIVE_1541),
                        _ => String::from(c64_firmware_ids::KERNAL),
                    }
                } else {
                    String::from(c64_firmware_ids::KERNAL)
                }
            }
            _ => lowered,
        },
        SystemId::Amiga => match lowered.as_str() {
            "amiga-kickstart" | "amiga_kickstart" | "kickstart" | "kick" | "ks" => {
                String::from(amiga_firmware_ids::KICKSTART)
            }
            s if s.starts_with("bios") || s.starts_with("firmware") => {
                String::from(amiga_firmware_ids::KICKSTART)
            }
            _ => lowered,
        },
        SystemId::Coleco => match lowered.as_str() {
            "coleco-bios" | "coleco_bios" | "os7" | "coleco-os7" => {
                String::from(coleco_firmware_ids::COLECO_BIOS)
            }
            s if s.starts_with("bios") || s.starts_with("firmware") => {
                String::from(coleco_firmware_ids::COLECO_BIOS)
            }
            _ => lowered,
        },
        SystemId::Atari => match lowered.as_str() {
            "a7800-bios" | "a7800_bios" | "atari-bios" | "7800-bios" => {
                String::from(atari_firmware_ids::A7800_BIOS)
            }
            s if s.starts_with("bios") || s.starts_with("firmware") => {
                String::from(atari_firmware_ids::A7800_BIOS)
            }
            _ => lowered,
        },
        SystemId::Lynx => match lowered.as_str() {
            "lynx-boot" | "lynx_boot" | "lynx-bios" | "lynxboot" | "boot" => {
                String::from(lynx_firmware_ids::LYNX_BOOT)
            }
            s if s.starts_with("bios") || s.starts_with("firmware") => {
                String::from(lynx_firmware_ids::LYNX_BOOT)
            }
            _ => lowered,
        },
        _ => raw_slot.to_string(),
    }
}

/// Parses `--cps-dips <A,B,C>` into `(dip_a, dip_b, dip_c)` (each decimal `0..=255`, `0x` hex,
/// or 2-digit hex fallback such as `FF,FE,FF`).
#[cfg(feature = "sys-cps")]
pub fn parse_cps_dips(raw: &str) -> Result<(u8, u8, u8), CliError> {
    let parts: Vec<&str> = raw.split(',').map(str::trim).collect();
    if parts.len() != 3 {
        return Err(CliError::InvalidArgument(format!(
            "invalid --cps-dips '{raw}' (expected 3 comma-separated bytes A,B,C, e.g. 0xFF,0xFF,0xFF)"
        )));
    }
    let parse_byte = |s: &str| -> Result<u8, CliError> {
        if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
            u8::from_str_radix(hex, 16)
                .map_err(|_| CliError::InvalidArgument(format!("invalid hex CPS DIP byte '{s}'")))
        } else if let Ok(v) = s.parse::<u8>() {
            Ok(v)
        } else {
            u8::from_str_radix(s, 16).map_err(|_| {
                CliError::InvalidArgument(format!(
                    "invalid CPS DIP byte '{s}' (expected 0..=255 or 0x00..=0xFF)"
                ))
            })
        }
    };
    Ok((
        parse_byte(parts[0])?,
        parse_byte(parts[1])?,
        parse_byte(parts[2])?,
    ))
}

/// Configuration passed into [`MachineFactory::create`] and [`mount_launch_assets`].
#[derive(Clone, Debug)]
pub struct MachineLaunchConfig {
    pub system: SystemId,
    pub media_path: Option<PathBuf>,
    pub extra_media_slots: Vec<(u8, PathBuf)>,
    pub bios_slots: Vec<(String, PathBuf)>,
    pub profile: Option<String>,
    pub region: Option<String>,
    /// Optional MSX Cartridge Slot A MegaROM mapper override (`MapperKind::from_slug`).
    pub mapper: Option<String>,
    /// Enable MSX-AUDIO (Yamaha Y8950 FM + ADPCM) expansion sound hardware (MSX only).
    pub msx_audio: bool,
    /// Enable MoonSound (Yamaha YMF278B OPL4 FM + 512 KiB PCM SRAM) expansion sound hardware (MSX only).
    pub moonsound: bool,
    /// Enable SNES Pseudo-HiRes horizontal blending (SNES only).
    pub snes_pseudo_hires: bool,
    /// SNES deinterlace mode (`weave` or `bob`; defaults to `weave`).
    pub snes_deinterlace: Option<String>,
    /// SNES Mouse port (`-1` = auto, `0` = Port 1, `1` = Port 2).
    pub snes_mouse_port: Option<i8>,
    /// NDS internal hardware 3D resolution scale factor (`1..=4`, default `1`).
    pub nds_3d_scale: Option<u8>,
    /// Enable NDS LCD color/gamma correction LUT (NDS only).
    pub nds_lcd_correction: bool,
    /// PSP internal hardware GU 3D resolution scale factor (`1..=4`, default `1`).
    pub psp_3d_scale: Option<u8>,
    /// Enable Stage 2 `WasmJitBackend` on PSP (`false` = Stage 1 IR+SIMD).
    pub psp_wasm_jit: bool,
    /// Enable Stage 2B Cranelift native JIT on supported systems (e.g. PSP on x86_64/aarch64).
    pub native_jit: bool,
    /// Enable PSP LCD color/gamma correction LUT (PSP only).
    pub psp_lcd_correction: bool,
    /// Enable GBA reflective LCD color/gamma correction LUT (GBA only).
    pub gba_lcd_color_correction: bool,
    /// Optional GB DMG 4-shade palette preset (`classic-olive`, `pocket-gray`, `grayscale`, or 4 `#RRGGBB` triples).
    pub gb_palette: Option<String>,
    /// Optional CGB reflective TFT LCD color-correction override (`None` defaults to `true`).
    pub gb_color_correction: Option<bool>,
    /// PSX internal `SHADER_PSX_3D` resolution scale factor (`1..=4`, default `1`).
    pub psx_scale: Option<u8>,
    /// Optional PSX PGXP sub-pixel perspective correction override (`None` defaults to `true`).
    pub psx_pgxp: Option<bool>,
    /// Optional PSX 4×4 Bayer dithering override (`None` defaults to `true`).
    pub psx_dither: Option<bool>,
    /// Optional PSX SIO0 controller mode (`digital` or `dualshock`; defaults to `dualshock`).
    pub psx_controller: Option<String>,
    /// Optional PCE HuC6260 VCE color space (`rgb` or `composite`; defaults to `rgb`).
    pub pce_color_space: Option<String>,
    /// Optional PCE authentic 16-sprite/scanline HuC6270 limit override (`None` defaults to `true`).
    pub pce_sprite_limit: Option<bool>,
    /// Optional PCE pad mode (`2-button` or `6-button`; defaults to `2-button`).
    pub pce_pad_mode: Option<String>,
    /// Enable PCE Button I Turbo rapid-fire switch.
    pub pce_turbo_i: bool,
    /// Enable PCE Button II Turbo rapid-fire switch.
    pub pce_turbo_ii: bool,
    /// Optional PC-8801 hardware boot mode (`v2` [default], `v1h`, `v1s`, `n`).
    pub pc88_mode: Option<String>,
    /// Enable 200-line CRT scanlines in PC-8801 `640×400` output.
    pub pc88_scanlines: bool,
    /// Optional 0-based sub-disk index for a multi-disk `.d88` mounted on PC-8801 Drive 1.
    pub pc88_disk_index: Option<usize>,
    /// Optional 0-based sub-disk index for a multi-disk `.d88` mounted on PC-8801 Drive 2.
    pub pc88_disk2_index: Option<usize>,
    /// Optional Mega Drive controller pad mode (`3-button` or `6-button`; defaults to `6-button`).
    pub md_pad_mode: Option<String>,
    /// Optional Mega Drive Interlace Mode 2 deinterlacer (`weave` [default] or `bob`).
    pub md_deinterlace: Option<String>,
    /// Enable Mega Drive horizontal composite/dither pseudo-transparency blending.
    pub md_composite_blend: bool,
    /// Optional Mega Drive YM7101 per-scanline sprite limit override (`None` defaults to `true`).
    pub md_sprite_limit: Option<bool>,
    /// Optional Mega Drive YM2612 9-bit DAC crossover ladder override (`None` defaults to `true`).
    pub md_ym2612_ladder: Option<bool>,
    /// Optional SMS YM2413 FM Sound Unit mode (`auto` [default], `on`, `off`).
    pub sms_fm_mode: Option<String>,
    /// Optional SMS/GG VDP sprite-per-line hardware limit override (`None` defaults to `true`).
    pub sms_sprite_limit: Option<bool>,
    /// Optional Game Gear backlit TFT LCD color correction override (`None` defaults to `true`).
    pub sms_gg_lcd_cc: Option<bool>,
    /// Optional Sharp X68000 / X68030 Main RAM capacity in MiB (`2..=12`).
    pub x68k_ram_mb: Option<u8>,
    /// Optional Sharp X68k Text Plane visibility (`None` defaults to `true`).
    pub x68k_text: Option<bool>,
    /// Optional Sharp X68k GVRAM visibility (`None` defaults to `true`).
    pub x68k_gvram: Option<bool>,
    /// Optional Sharp X68k Cynthia Sprites visibility (`None` defaults to `true`).
    pub x68k_sprites: Option<bool>,
    /// Optional Sharp X68k Cynthia BG0/BG1 visibility (`None` defaults to `true`).
    pub x68k_bg: Option<bool>,
    /// Raise Sharp X68k Cynthia per-scanline sprite limit from 32 to 128.
    pub x68k_extended_sprites: bool,
    /// Optional Sharp X68k persistent `--save` file (sparse `WCOV` HDD overlay or 16 KiB `.srm` SRAM).
    pub x68k_save_path: Option<PathBuf>,
    /// Optional PC-98 sound board override (`auto` [default], `26k`, `86`, `86-cs4231`).
    pub pc98_sound: Option<String>,
    /// Enable 24 kHz CRT scanlines in PC-98 `640×400` output.
    pub pc98_scanlines: bool,
    /// Optional 0-based sub-disk index for a multi-disk `.d88` mounted on PC-98 FDD0.
    pub pc98_disk_index: Option<usize>,
    /// Optional 0-based sub-disk index for a multi-disk `.d88` mounted on PC-98 FDD1.
    pub pc98_disk2_index: Option<usize>,
    /// Internal N64 RDP resolution scale factor (`1..=4`, default `1`).
    pub n64_scale: Option<u8>,
    /// Optional N64 RSP execution mode (`lle` [default] or `hle`).
    pub n64_rsp_mode: Option<String>,
    /// Optional N64 RDP presentation mode (`webgpu-lle` [default] or `hle`).
    pub n64_rdp_mode: Option<String>,
    /// Optional N64 Expansion Pak (8 MiB vs 4 MiB) override (`None` defaults to `true`).
    pub n64_expansion_pak: Option<bool>,
    /// Optional N64 VI AA/divot filter override (`None` defaults to `true`).
    pub n64_vi_aa_divot: Option<bool>,
    /// Optional N64 VI gamma curve override (`None` defaults to `true`).
    pub n64_vi_gamma: Option<bool>,
    /// Optional N64 16:9 widescreen aspect hack.
    pub n64_widescreen: bool,
    /// Optional N64 controller accessory pak specs (`<kind>` for Port 1 or `<1..=4>=<kind>`).
    pub n64_pak: Vec<String>,
    /// Enable Stage 2A `Vr4300WasmJitBackend` on N64 (`false` = Stage 1 IR).
    pub n64_wasm_jit: bool,
    /// Internal Sega Dreamcast PowerVR2 resolution scale factor (`1..=4`, default `1`).
    pub dc_scale: Option<u8>,
    /// Optional Dreamcast AV cable mode (`vga`, `ntsc`, `pal`, `rgb`, or `composite`).
    pub dc_cable: Option<String>,
    /// Optional Dreamcast PowerVR2 OIT override (`None` defaults to `true`).
    pub dc_oit: Option<bool>,
    /// Optional Dreamcast PowerVR2 2-volume Modifier Volumes override (`None` defaults to `true`).
    pub dc_modifier_volumes: Option<bool>,
    /// Optional Dreamcast 16:9 widescreen aspect hack.
    pub dc_widescreen: bool,
    /// Optional Dreamcast VMU `48×32` LCD (`display_id = 1`) override (`None` defaults to `true`).
    pub dc_show_vmu_lcd: Option<bool>,
    /// Optional Dreamcast Maple port accessory specs (`<kind>` for Port 1 or `<1..=4>=<kind>`).
    pub dc_maple: Vec<String>,
    /// Enable Stage 2A `Sh4WasmJitBackend` on Dreamcast (`false` = Stage 1 IR).
    pub dc_wasm_jit: bool,
    /// Internal Sega Saturn VDP1 resolution scale factor (`1..=4`, default `1`).
    pub saturn_scale: Option<u8>,
    /// Optional Sega Saturn VDP1 smooth 50% mesh alpha (`None` defaults to `false` [checkerboard dither]).
    pub saturn_mesh_smooth: Option<bool>,
    /// Optional Sega Saturn VDP2 Bob deinterlacing (`None` defaults to `false` [Weave]).
    pub saturn_deinterlace_bob: Option<bool>,
    /// Optional Sega Saturn Expansion Cartridge Slot (`auto`, `none`, `ram-1m`, `ram-4m`, `bup-512k`, `bup-4m`, `rom`).
    pub saturn_cart_slot: Option<String>,
    /// Optional Sega Saturn controller pad mode (`standard-6btn` [default] or `3d-pad`).
    pub saturn_pad_mode: Option<String>,
    /// Enable Stage 2A `Sh2WasmJitBackend` on Sega Saturn (`false` = Stage 1 IR).
    pub saturn_wasm_jit: bool,
    /// Optional Sega 32X controller pad mode (`6button` [default] or `3button`).
    pub sega32x_pad_mode: Option<String>,
    /// Optional Sega 32X horizontal composite/dither blend override (`None` defaults to `false`).
    pub sega32x_composite_blend: Option<bool>,
    /// Enable Stage 2A `Sh2WasmJitBackend` on Sega 32X (`false` = Stage 1 IR).
    pub sega32x_wasm_jit: bool,
    /// Optional Neo Geo hardware mode (`aes` [default] or `mvs`).
    pub neogeo_mode: Option<String>,
    /// Optional Neo Geo `304×224` horizontal overscan crop override (`None` defaults to `false`).
    pub neogeo_crop_overscan: Option<bool>,
    /// Optional Neo Geo authentic 96-sprite/scanline LSPC2 limit override (`None` defaults to `true`).
    pub neogeo_sprite_limit: Option<bool>,
    /// Optional Neo Geo BIOS execution mode (`auto` [default], `hle`, or `bios`).
    pub neogeo_bios_mode: Option<String>,
    /// Optional Neo Geo MVS 8-bit DIP switch bitmask (`None` defaults to `0x00`).
    pub neogeo_dip_switches: Option<u8>,
    /// Optional Capcom CPS board override (`auto` [default], `cps1`, `cps1-qsound`, `cps2`).
    pub cps_board: Option<String>,
    /// Optional Capcom CPS screen rotation (`normal` [default], `tate-cw`, `tate-ccw`).
    pub cps_rotation: Option<String>,
    /// Optional Capcom CPS automatic TATE D-pad rotation override (`None` defaults to `true`).
    pub cps_tate_rotate_controls: Option<bool>,
    /// Optional Capcom CPS player count (`2` [default] or `4`).
    pub cps_players: Option<u8>,
    /// Optional Capcom CPS clean-room HLE QSound spatial echo override (`None` defaults to `true`).
    pub cps_qsound_echo: Option<bool>,
    /// Optional Capcom CPS-1 DIP switches (`A,B,C`, e.g. `0xFF,0xFF,0xFF`).
    pub cps_dips: Option<String>,
    /// Optional WonderSwan screen orientation (`auto` [default], `horizontal`, `vertical`).
    pub ws_orientation: Option<String>,
    /// Optional WonderSwan automatic X/Y directional rotation in vertical TATE mode (`None` defaults to `true`).
    pub ws_auto_rotate_controls: Option<bool>,
    /// Optional WonderSwan Color reflective TFT LCD color correction (`None` defaults to `true`).
    pub ws_lcd_color_correction: Option<bool>,
    /// Optional WonderSwan passive STN/FSTN LCD persistence ghosting (`None` defaults to `false`).
    pub ws_lcd_persistence: Option<bool>,
    /// Optional WonderSwan Mono 8-shade palette (`classic` [default], `grayscale`, `amber`).
    pub ws_mono_palette: Option<String>,
    /// Optional Neo Geo Pocket system language (`en` [default] or `jp`).
    pub ngp_language: Option<String>,
    /// Optional Neo Geo Pocket Color reflective TFT LCD color correction (`None` defaults to `true`).
    pub ngp_lcd_color_correction: Option<bool>,
    /// Optional Neo Geo Pocket Mono K1GE 8-shade palette (`grayscale` [default], `k1ge-green`, `k1ge-amber`, `k1ge-red`).
    pub ngp_mono_palette: Option<String>,
    /// Optional Neo Geo Pocket BIOS execution mode (`auto` [default], `hle`, `bios`).
    pub ngp_bios_mode: Option<String>,
    /// Optional Virtual Boy stereo presentation mode (`anaglyph-red-cyan` [default], `2d-red`, `2d-grayscale`, `sbs-3d`, `anaglyph-red-blue`).
    pub vb_stereo_mode: Option<String>,
    /// Optional Virtual Boy 2D single-eye selection (`left` [default] or `right`).
    pub vb_eye_select: Option<String>,
    /// Optional Virtual Boy anaglyph crosstalk suppression percentage (`0..=100`, default `0`).
    pub vb_anaglyph_ghosting: Option<u8>,
    /// Optional Virtual Boy stereo parallax scale percentage (`0..=200`, default `100`).
    pub vb_parallax_scale: Option<u16>,
    /// Optional IBM PC / MS-DOS RAM size in MiB (`1..=64`, clamped per profile).
    pub dos_ram_mb: Option<u8>,
    /// Optional IBM PC / MS-DOS mathematical NTSC CGA composite artifact-color mode (`None` -> `false`).
    pub dos_cga_composite: Option<bool>,
    /// Enable opt-in Stage 2A `jit-wasm` execution on MS-DOS (`false` = Stage 1 IR / native JIT).
    pub dos_wasm_jit: bool,
    /// Optional IBM PC / MS-DOS persistent `--save` file (sparse `WCOV` HDD_C overlay).
    pub dos_save_path: Option<PathBuf>,
    /// Optional Fujitsu FM Towns RAM size in MiB (`2..=32`, clamped per profile).
    pub fmtowns_ram_mb: Option<u8>,
    /// Optional Fujitsu FM Towns CRT scanline mode (`off` [default], `15khz`, `31khz`).
    pub fmtowns_scanlines: Option<String>,
    /// Enable opt-in Stage 2A `jit-wasm` execution on FM Towns (`false` = Stage 1 IR / native JIT).
    pub fmtowns_wasm_jit: bool,
    /// Optional Fujitsu FM Towns persistent `--save` file (sparse `WCOV` HDD0 overlay or 8 KiB CMOS).
    pub fmtowns_save_path: Option<PathBuf>,
    /// Optional Sega Mega-CD controller pad mode (`3-button` or `6-button`; defaults to `6-button`).
    pub mcd_pad_mode: Option<String>,
    /// Optional Sega Mega-CD Interlace Mode 2 deinterlacer (`weave` [default] or `bob`).
    pub mcd_deinterlace: Option<String>,
    /// Optional Sega Mega-CD horizontal composite/dither blend override (`None` -> `false`).
    pub mcd_composite_blend: Option<bool>,
    /// Optional Sega Mega-CD 128 KiB Backup RAM Cartridge override (`None` -> `true`).
    pub mcd_bram_cart: Option<bool>,
    /// Optional Commodore 64 SID model (`6581` [default] or `8580`).
    pub c64_sid_model: Option<String>,
    /// Optional Commodore 64 MOS 8580 SID digi-boost override (`None` -> `false`).
    pub c64_digi_boost: Option<bool>,
    /// Optional Commodore 64 VIC-II borders override (`None` -> `true`).
    pub c64_show_borders: Option<bool>,
    /// Optional Commodore 64 Joystick Port 1/2 swap override (`None` -> `false`).
    pub c64_joy_swap: Option<bool>,
    /// Optional Commodore 1351 proportional mouse mode override (`None` -> `false`).
    pub c64_mouse_1351: Option<bool>,
    /// Optional Commodore 64 cycle-synced 1541 drive override (`None` -> `false`).
    pub c64_true_drive_1541: Option<bool>,
    /// Optional Commodore 64 persistent `--save` file (growable EasyFlash overlay / disk save).
    pub c64_save_path: Option<PathBuf>,
    /// Optional Commodore Amiga Chip RAM KiB (`512 | 1024 | 2048`).
    pub amiga_chip_ram_kb: Option<u16>,
    /// Optional Commodore Amiga Slow RAM KiB (`0 | 512`).
    pub amiga_slow_ram_kb: Option<u16>,
    /// Optional Commodore Amiga Zorro II Fast RAM MiB (`0 | 2 | 4 | 8`).
    pub amiga_fast_ram_mb: Option<u8>,
    /// Optional Commodore Amiga deinterlacing strategy (`weave` [default] or `bob`).
    pub amiga_deinterlace: Option<String>,
    /// Optional Commodore Amiga A500 audio low-pass filter (`auto` [default], `on`, `off`).
    pub amiga_audio_filter: Option<String>,
    /// Optional Commodore Amiga Paula stereo separation (`0..=100`, default `70`).
    pub amiga_stereo_sep: Option<u8>,
    /// Optional Commodore Amiga floppy turbo-seek override (`None` -> `false`).
    pub amiga_floppy_turbo: Option<bool>,
    /// Optional Commodore Amiga CD32 7-button pad mode override (`None` -> `false`).
    pub amiga_cd32_pad: Option<bool>,
    /// Optional Commodore Amiga persistent `--save` file (sparse `WCOV` `HDF0` overlay).
    pub amiga_save_path: Option<PathBuf>,
    /// Optional ColecoVision Super Game Module override (`None` -> `false`).
    pub coleco_sgm: Option<bool>,
    /// Optional ColecoVision TMS9918A 4-sprites-per-line limit (`None` -> `true`).
    pub coleco_sprite_limit: Option<bool>,
    /// Optional ColecoVision `288x216` overscan border override (`None` -> `false`).
    pub coleco_overscan_border: Option<bool>,
    /// Optional ColecoVision BIOS mode (`auto` | `hle` | `bios`).
    pub coleco_bios_mode: Option<String>,
    /// Optional ColecoVision controller mode (`standard` | `super-action` | `roller`).
    pub coleco_controller: Option<String>,
    /// Optional Atari console model override (`auto` | `atari2600` | `atari7800`).
    pub atari_model: Option<String>,
    /// Optional Atari 2600 phosphor-persistence blend (`None` -> `false`).
    pub atari_phosphor_blend: Option<bool>,
    /// Optional Atari 7800 NTSC artifact-color blend (`None` -> `false`).
    pub atari_artifact_colors: Option<bool>,
    /// Optional Atari controller mode (`joystick` | `paddle` | `proline`).
    pub atari_controller: Option<String>,
    /// Optional Atari 7800 cartridge POKEY mode (`auto` | `off` | `4000` | `0450`).
    pub atari_pokey: Option<String>,
    /// Optional Atari 7800 High Score Cart NVRAM override (`None` -> `true`).
    pub atari_hsc: Option<bool>,
    /// Optional Atari Lynx model override (`lynx1` | `lynx2`).
    pub lynx_model: Option<String>,
    /// Optional Atari Lynx orientation (`auto` | `normal` | `left-90` | `right-90`).
    pub lynx_orientation: Option<String>,
    /// Optional Atari Lynx automatic TATE D-Pad remapping (`None` -> `true`).
    pub lynx_auto_rotate_controls: Option<bool>,
    /// Optional Atari Lynx backlit LCD color correction (`None` -> `true`).
    pub lynx_lcd_color_correction: Option<bool>,
    /// Optional Atari Lynx LCD dot-grid overlay (`None` -> `false`).
    pub lynx_lcd_grid: Option<bool>,
    /// Optional Atari Lynx Boot ROM mode (`auto` | `hle` | `bios`).
    pub lynx_bios_mode: Option<String>,
    /// Optional built-in synthetic smoke case identifier (used by `test-suite` manifests).
    pub smoke_case: Option<String>,
    /// When `true` (default for CLI `run`/`bench`/`debug`/`tui`), writable media slots like
    /// MSX `.dsk`, SNES `.srm`, NDS `.sav`, PSP `ms0:/`, GBA `.sav`, GB/GBC `.sav`/`.rtc`,
    /// PSX `mc0`/`mc1` `.mcr`, PCE 2 KiB BRAM `.brm`, and PC-88 `.d88`/`.d77`/`.dsk` flush
    /// back to disk. Set to `false` in `test-suite` runs so shared test fixtures are never
    /// mutated on disk.
    pub writable_file_backing: bool,
}

impl MachineLaunchConfig {
    /// Convenience constructor for single-media launches with default writable file backing.
    pub fn new(system: SystemId, media_path: Option<PathBuf>) -> Self {
        Self {
            system,
            media_path,
            extra_media_slots: Vec::new(),
            bios_slots: Vec::new(),
            profile: None,
            region: None,
            mapper: None,
            msx_audio: false,
            moonsound: false,
            snes_pseudo_hires: false,
            snes_deinterlace: None,
            snes_mouse_port: None,
            nds_3d_scale: None,
            nds_lcd_correction: false,
            psp_3d_scale: None,
            psp_wasm_jit: false,
            native_jit: false,
            psp_lcd_correction: false,
            gba_lcd_color_correction: false,
            gb_palette: None,
            gb_color_correction: None,
            psx_scale: None,
            psx_pgxp: None,
            psx_dither: None,
            psx_controller: None,
            pce_color_space: None,
            pce_sprite_limit: None,
            pce_pad_mode: None,
            pce_turbo_i: false,
            pce_turbo_ii: false,
            pc88_mode: None,
            pc88_scanlines: false,
            pc88_disk_index: None,
            pc88_disk2_index: None,
            md_pad_mode: None,
            md_deinterlace: None,
            md_composite_blend: false,
            md_sprite_limit: None,
            md_ym2612_ladder: None,
            sms_fm_mode: None,
            sms_sprite_limit: None,
            sms_gg_lcd_cc: None,
            x68k_ram_mb: None,
            x68k_text: None,
            x68k_gvram: None,
            x68k_sprites: None,
            x68k_bg: None,
            x68k_extended_sprites: false,
            x68k_save_path: None,
            pc98_sound: None,
            pc98_scanlines: false,
            pc98_disk_index: None,
            pc98_disk2_index: None,
            n64_scale: None,
            n64_rsp_mode: None,
            n64_rdp_mode: None,
            n64_expansion_pak: None,
            n64_vi_aa_divot: None,
            n64_vi_gamma: None,
            n64_widescreen: false,
            n64_pak: Vec::new(),
            n64_wasm_jit: false,
            dc_scale: None,
            dc_cable: None,
            dc_oit: None,
            dc_modifier_volumes: None,
            dc_widescreen: false,
            dc_show_vmu_lcd: None,
            dc_maple: Vec::new(),
            dc_wasm_jit: false,
            saturn_scale: None,
            saturn_mesh_smooth: None,
            saturn_deinterlace_bob: None,
            saturn_cart_slot: None,
            saturn_pad_mode: None,
            saturn_wasm_jit: false,
            sega32x_pad_mode: None,
            sega32x_composite_blend: None,
            sega32x_wasm_jit: false,
            neogeo_mode: None,
            neogeo_crop_overscan: None,
            neogeo_sprite_limit: None,
            neogeo_bios_mode: None,
            neogeo_dip_switches: None,
            cps_board: None,
            cps_rotation: None,
            cps_tate_rotate_controls: None,
            cps_players: None,
            cps_qsound_echo: None,
            cps_dips: None,
            ws_orientation: None,
            ws_auto_rotate_controls: None,
            ws_lcd_color_correction: None,
            ws_lcd_persistence: None,
            ws_mono_palette: None,
            ngp_language: None,
            ngp_lcd_color_correction: None,
            ngp_mono_palette: None,
            ngp_bios_mode: None,
            vb_stereo_mode: None,
            vb_eye_select: None,
            vb_anaglyph_ghosting: None,
            vb_parallax_scale: None,
            dos_ram_mb: None,
            dos_cga_composite: None,
            dos_wasm_jit: false,
            dos_save_path: None,
            fmtowns_ram_mb: None,
            fmtowns_scanlines: None,
            fmtowns_wasm_jit: false,
            fmtowns_save_path: None,
            mcd_pad_mode: None,
            mcd_deinterlace: None,
            mcd_composite_blend: None,
            mcd_bram_cart: None,
            c64_sid_model: None,
            c64_digi_boost: None,
            c64_show_borders: None,
            c64_joy_swap: None,
            c64_mouse_1351: None,
            c64_true_drive_1541: None,
            c64_save_path: None,
            amiga_chip_ram_kb: None,
            amiga_slow_ram_kb: None,
            amiga_fast_ram_mb: None,
            amiga_deinterlace: None,
            amiga_audio_filter: None,
            amiga_stereo_sep: None,
            amiga_floppy_turbo: None,
            amiga_cd32_pad: None,
            amiga_save_path: None,
            coleco_sgm: None,
            coleco_sprite_limit: None,
            coleco_overscan_border: None,
            coleco_bios_mode: None,
            coleco_controller: None,
            atari_model: None,
            atari_phosphor_blend: None,
            atari_artifact_colors: None,
            atari_controller: None,
            atari_pokey: None,
            atari_hsc: None,
            lynx_model: None,
            lynx_orientation: None,
            lynx_auto_rotate_controls: None,
            lynx_lcd_color_correction: None,
            lynx_lcd_grid: None,
            lynx_bios_mode: None,
            smoke_case: None,
            writable_file_backing: true,
        }
    }

    /// Returns a human-readable primary media label (for benchmark/TUI titles).
    pub fn media_display_label(&self) -> String {
        if let Some(p) = &self.media_path {
            return p.display().to_string();
        }
        if let Some((_, p)) = self.extra_media_slots.first() {
            return p.display().to_string();
        }
        if let Some((_, p)) = self.bios_slots.first() {
            return p.display().to_string();
        }
        format!("{}-bios", self.system)
    }
}

/// Abstract factory for instantiating system engines (`Box<dyn CliMachine>`).
pub trait MachineFactory {
    fn create(&self, config: &MachineLaunchConfig) -> Result<Box<dyn CliMachine>, CliError>;
}

/// Default production machine factory wiring implemented Phase 1–4 engines (NES, MSX, SNES, NDS).
#[derive(Copy, Clone, Debug, Default)]
pub struct DefaultMachineFactory;

impl MachineFactory for DefaultMachineFactory {
    fn create(&self, config: &MachineLaunchConfig) -> Result<Box<dyn CliMachine>, CliError> {
        if config.system != SystemId::Msx {
            if let Some(raw_mapper) = config.mapper.as_deref() {
                return Err(CliError::InvalidArgument(format!(
                    "--mapper '{raw_mapper}' is only supported for '--system msx'"
                )));
            }
        }

        match config.system {
            SystemId::Nes => {
                #[cfg(feature = "sys-nes")]
                {
                    let region = match config.region.as_deref() {
                        Some(r) if r.eq_ignore_ascii_case("pal") => NesRegion::Pal,
                        _ => NesRegion::Ntsc,
                    };
                    Ok(Box::new(NesMachine::with_config(NesConfig {
                        region,
                        overscan_crop: false,
                    })))
                }
                #[cfg(not(feature = "sys-nes"))]
                {
                    Err(disabled_system_error(SystemId::Nes, "sys-nes"))
                }
            }
            SystemId::Msx => {
                #[cfg(feature = "sys-msx")]
                {
                    let profile = match config.profile.as_deref() {
                        Some(raw) => MsxProfile::from_slug(raw).ok_or_else(|| {
                            CliError::InvalidArgument(format!(
                                "unknown MSX profile '{raw}' (expected one of: msx1, msx2, msx2plus, korean-msx2, korean-msx2plus)"
                            ))
                        })?,
                        None => MsxProfile::Msx2Plus,
                    };
                    let region = match config.region.as_deref() {
                        Some(raw) => MsxRegion::from_slug(raw).ok_or_else(|| {
                            CliError::InvalidArgument(format!(
                                "unknown MSX region '{raw}' (expected one of: ntsc, pal)"
                            ))
                        })?,
                        None => MsxRegion::Ntsc,
                    };
                    if let Some(raw_mapper) = config.mapper.as_deref() {
                        let _ = parse_msx_mapper(raw_mapper)?;
                    }
                    let mut msx_cfg = MsxConfig::for_profile(profile).with_region(region);
                    if config.msx_audio {
                        msx_cfg.enable_msx_audio = true;
                    }
                    if config.moonsound {
                        msx_cfg.enable_moonsound = true;
                    }
                    Ok(Box::new(MsxMachine::with_config(msx_cfg)))
                }
                #[cfg(not(feature = "sys-msx"))]
                {
                    Err(disabled_system_error(SystemId::Msx, "sys-msx"))
                }
            }
            SystemId::Snes => {
                #[cfg(feature = "sys-snes")]
                {
                    let mut snes_cfg = SnesConfig::default();
                    if let Some(raw_region) = config.region.as_deref() {
                        let region = SnesRegion::from_slug(raw_region).ok_or_else(|| {
                            CliError::InvalidArgument(format!(
                                "unknown SNES region '{raw_region}' (expected one of: ntsc, pal)"
                            ))
                        })?;
                        snes_cfg = snes_cfg.with_region(region);
                    }
                    let deinterlace = match config.snes_deinterlace.as_deref() {
                        Some(raw) => SnesDeinterlaceMode::from_slug(raw).ok_or_else(|| {
                            CliError::InvalidArgument(format!(
                                "unknown SNES deinterlace mode '{raw}' (expected one of: weave, bob)"
                            ))
                        })?,
                        None => SnesDeinterlaceMode::Weave,
                    };
                    snes_cfg = snes_cfg.with_video(SnesVideoOptions {
                        pseudo_hires_blend: config.snes_pseudo_hires,
                        deinterlace,
                    });
                    let mouse_port = match config.snes_mouse_port {
                        None | Some(-1) => None,
                        Some(0) => Some(0),
                        Some(1) => Some(1),
                        Some(other) => {
                            return Err(CliError::InvalidArgument(format!(
                                "invalid SNES mouse port '{other}' (expected -1, 0, or 1)"
                            )));
                        }
                    };
                    snes_cfg = snes_cfg.with_mouse_port(mouse_port);
                    Ok(Box::new(SnesMachine::with_config(snes_cfg)))
                }
                #[cfg(not(feature = "sys-snes"))]
                {
                    Err(disabled_system_error(SystemId::Snes, "sys-snes"))
                }
            }
            SystemId::Nds => {
                #[cfg(feature = "sys-nds")]
                {
                    let scale = match config.nds_3d_scale {
                        None => 1,
                        Some(s @ 1..=4) => s,
                        Some(other) => {
                            return Err(CliError::InvalidArgument(format!(
                                "invalid NDS 3D scale '{other}' (expected 1..=4)"
                            )));
                        }
                    };
                    let nds_cfg = NdsConfig::default()
                        .with_internal_3d_scale(scale)
                        .with_lcd_color_correction(config.nds_lcd_correction);
                    Ok(Box::new(NdsMachine::with_config(nds_cfg)))
                }
                #[cfg(not(feature = "sys-nds"))]
                {
                    Err(disabled_system_error(SystemId::Nds, "sys-nds"))
                }
            }
            SystemId::Psp => {
                #[cfg(feature = "sys-psp")]
                {
                    let scale = match config.psp_3d_scale {
                        None => 1,
                        Some(s @ 1..=4) => s,
                        Some(other) => {
                            return Err(CliError::InvalidArgument(format!(
                                "invalid PSP 3D scale '{other}' (expected 1..=4)"
                            )));
                        }
                    };
                    if config.native_jit && config.psp_wasm_jit {
                        return Err(CliError::InvalidArgument(String::from(
                            "--native-jit and --psp-wasm-jit cannot be enabled together",
                        )));
                    }
                    let psp_cfg = PspConfig::default()
                        .with_internal_3d_scale(scale)
                        .with_software_3d_enabled(true)
                        .with_use_wasm_jit(config.psp_wasm_jit)
                        .with_headless_utility_auto_confirm(true);
                    let mut machine = if config.native_jit {
                        #[cfg(feature = "native-jit")]
                        {
                            PspMachine::with_config_native_jit(psp_cfg)
                        }
                        #[cfg(not(feature = "native-jit"))]
                        {
                            return Err(CliError::InvalidArgument(String::from(
                                "--native-jit is not enabled in this CLI build (recompile with `--features native-jit`)",
                            )));
                        }
                    } else {
                        PspMachine::with_config(psp_cfg)
                    };
                    machine.set_psp_3d_scale(scale);
                    machine.set_software_3d_enabled(true);
                    machine.set_use_wasm_jit(config.psp_wasm_jit);
                    machine.set_headless_utility_auto_confirm(true);
                    machine.set_lcd_color_correction(config.psp_lcd_correction);
                    Ok(Box::new(machine))
                }
                #[cfg(not(feature = "sys-psp"))]
                {
                    Err(disabled_system_error(SystemId::Psp, "sys-psp"))
                }
            }
            SystemId::Gba => {
                #[cfg(feature = "sys-gba")]
                {
                    let gba_cfg = GbaConfig::default()
                        .with_lcd_color_correction(config.gba_lcd_color_correction);
                    Ok(Box::new(GbaMachine::with_config(gba_cfg)))
                }
                #[cfg(not(feature = "sys-gba"))]
                {
                    Err(disabled_system_error(SystemId::Gba, "sys-gba"))
                }
            }
            SystemId::Gb => {
                #[cfg(feature = "sys-gb")]
                {
                    let profile = match config.profile.as_deref() {
                        Some(raw) => GbHardwareProfile::from_slug(raw).ok_or_else(|| {
                            CliError::InvalidArgument(format!(
                                "unknown GB profile '{raw}' (expected one of: auto, dmg, cgb)"
                            ))
                        })?,
                        None => GbHardwareProfile::Auto,
                    };
                    let dmg_palette = match config.gb_palette.as_deref() {
                        Some(raw) => parse_gb_dmg_palette(raw)?,
                        None => DMG_PALETTE_CLASSIC_OLIVE,
                    };
                    let color_correction = config.gb_color_correction.unwrap_or(true);
                    Ok(Box::new(GbMachine::with_config(GbConfig {
                        profile,
                        dmg_palette,
                        color_correction,
                    })))
                }
                #[cfg(not(feature = "sys-gb"))]
                {
                    Err(disabled_system_error(SystemId::Gb, "sys-gb"))
                }
            }
            SystemId::Psx => {
                #[cfg(feature = "sys-psx")]
                {
                    let region = match config.region.as_deref() {
                        None => PsxRegion::Auto,
                        Some(raw) => match raw.trim().to_ascii_lowercase().as_str() {
                            "auto" => PsxRegion::Auto,
                            "ntsc" | "ntsc-u" | "ntsc-j" | "us" | "jp" | "60hz" => PsxRegion::Ntsc,
                            "pal" | "eu" | "europe" | "50hz" => PsxRegion::Pal,
                            _ => {
                                return Err(CliError::InvalidArgument(format!(
                                    "unknown PSX region '{raw}' (expected one of: auto, ntsc, pal)"
                                )));
                            }
                        },
                    };
                    let scale = match config.psx_scale {
                        None => 1,
                        Some(s @ 1..=4) => s,
                        Some(other) => {
                            return Err(CliError::InvalidArgument(format!(
                                "invalid PSX 3D scale '{other}' (expected 1..=4)"
                            )));
                        }
                    };
                    let controller_mode = match config.psx_controller.as_deref() {
                        None => PsxControllerMode::DualShock,
                        Some(raw) => match raw.trim().to_ascii_lowercase().as_str() {
                            "digital" | "standard" | "pad" => PsxControllerMode::Digital,
                            "dualshock" | "analog" => PsxControllerMode::DualShock,
                            _ => {
                                return Err(CliError::InvalidArgument(format!(
                                    "unknown PSX controller mode '{raw}' (expected one of: digital, dualshock)"
                                )));
                            }
                        },
                    };
                    let video = PsxVideoOptions {
                        resolution_scale: scale,
                        pgxp_enabled: config.psx_pgxp.unwrap_or(true),
                        dithering: config.psx_dither.unwrap_or(true),
                        ..PsxVideoOptions::default()
                    };
                    let psx_cfg = PsxConfig::default()
                        .with_region(region)
                        .with_video(video)
                        .with_controller_mode(controller_mode)
                        .with_software_3d_enabled(true);
                    Ok(Box::new(PsxMachine::with_config(psx_cfg)))
                }
                #[cfg(not(feature = "sys-psx"))]
                {
                    Err(disabled_system_error(SystemId::Psx, "sys-psx"))
                }
            }
            SystemId::Pce => {
                #[cfg(feature = "sys-pce")]
                {
                    let profile = match config.profile.as_deref() {
                        None => PceHardwareProfile::Auto,
                        Some(raw) => PceHardwareProfile::from_slug(raw).ok_or_else(|| {
                            CliError::InvalidArgument(format!(
                                "unknown PCE profile '{raw}' (expected one of: auto, pce, supergrafx, cdrom2, super-cdrom2, arcade-card)"
                            ))
                        })?,
                    };
                    let color_space = match config.pce_color_space.as_deref() {
                        None => PceColorSpace::Rgb,
                        Some(raw) => match raw.trim().to_ascii_lowercase().as_str() {
                            "rgb" => PceColorSpace::Rgb,
                            "composite" | "ntsc" => PceColorSpace::Composite,
                            _ => {
                                return Err(CliError::InvalidArgument(format!(
                                    "unknown PCE color space '{raw}' (expected one of: rgb, composite)"
                                )));
                            }
                        },
                    };
                    let pad_mode = match config.pce_pad_mode.as_deref() {
                        None => PcePadMode::TwoButton,
                        Some(raw) => match raw.trim().to_ascii_lowercase().as_str() {
                            "2-button" | "2btn" | "2" | "standard" => PcePadMode::TwoButton,
                            "6-button" | "6btn" | "avenue6" | "6" => PcePadMode::SixButton,
                            _ => {
                                return Err(CliError::InvalidArgument(format!(
                                    "unknown PCE pad mode '{raw}' (expected one of: 2-button, 6-button)"
                                )));
                            }
                        },
                    };
                    let pce_cfg = PceConfig {
                        profile,
                        video: PceVideoOptions {
                            color_space,
                            sprite_limit: config.pce_sprite_limit.unwrap_or(true),
                        },
                        pad: PcePadConfig {
                            mode: pad_mode,
                            turbo_i: config.pce_turbo_i,
                            turbo_ii: config.pce_turbo_ii,
                        },
                    };
                    Ok(Box::new(PceMachine::with_config(pce_cfg)))
                }
                #[cfg(not(feature = "sys-pce"))]
                {
                    Err(disabled_system_error(SystemId::Pce, "sys-pce"))
                }
            }
            SystemId::Pc88 => {
                #[cfg(feature = "sys-pc88")]
                {
                    let profile = match config.profile.as_deref() {
                        Some(raw) => Pc88Profile::from_slug(raw).ok_or_else(|| {
                            CliError::InvalidArgument(format!(
                                "unknown PC-88 profile '{raw}' (expected one of: pc8801mk2sr, mk2sr, pc8801ma, ma)"
                            ))
                        })?,
                        None => Pc88Profile::Mk2Sr,
                    };
                    let mode = match config.pc88_mode.as_deref() {
                        Some(raw) => Pc88BootMode::from_slug(raw).ok_or_else(|| {
                            CliError::InvalidArgument(format!(
                                "unknown PC-88 mode '{raw}' (expected one of: v2, v1h, v1s, n)"
                            ))
                        })?,
                        None => Pc88BootMode::V2,
                    };
                    let pc88_cfg = Pc88Config::for_profile(profile)
                        .with_mode(mode)
                        .with_scanlines_200(config.pc88_scanlines);
                    Ok(Box::new(Pc88Machine::with_config(pc88_cfg)))
                }
                #[cfg(not(feature = "sys-pc88"))]
                {
                    Err(disabled_system_error(SystemId::Pc88, "sys-pc88"))
                }
            }
            SystemId::Md => {
                #[cfg(feature = "sys-md")]
                {
                    let region = match config.region.as_deref() {
                        None => MdRegionSetting::Auto,
                        Some(raw) => match raw.trim().to_ascii_lowercase().as_str() {
                            "auto" => MdRegionSetting::Auto,
                            "ntsc" | "ntsc-u" | "ntsc_u" | "usa" | "us" | "u" => {
                                MdRegionSetting::NtscU
                            }
                            "ntsc-j" | "ntsc_j" | "jpn" | "jp" | "japan" | "j" => {
                                MdRegionSetting::NtscJ
                            }
                            "pal" | "eur" | "eu" | "europe" | "e" => MdRegionSetting::Pal,
                            _ => {
                                return Err(CliError::InvalidArgument(format!(
                                    "unknown Mega Drive region '{raw}' (expected one of: auto, ntsc-u, ntsc-j, pal)"
                                )));
                            }
                        },
                    };
                    let pad_mode = match config.md_pad_mode.as_deref() {
                        None => MdPadMode::SixButton,
                        Some(raw) => match raw.trim().to_ascii_lowercase().as_str() {
                            "6-button" | "6button" | "6btn" | "6" => MdPadMode::SixButton,
                            "3-button" | "3button" | "3btn" | "3" => MdPadMode::ThreeButton,
                            _ => {
                                return Err(CliError::InvalidArgument(format!(
                                    "unknown Mega Drive pad mode '{raw}' (expected one of: 3-button, 6-button)"
                                )));
                            }
                        },
                    };
                    let deinterlace_bob = match config.md_deinterlace.as_deref() {
                        None => false,
                        Some(raw) => match raw.trim().to_ascii_lowercase().as_str() {
                            "weave" => false,
                            "bob" => true,
                            _ => {
                                return Err(CliError::InvalidArgument(format!(
                                    "unknown Mega Drive deinterlace mode '{raw}' (expected one of: weave, bob)"
                                )));
                            }
                        },
                    };
                    let md_cfg = MdConfig {
                        region,
                        pad_mode,
                        video_options: MdVideoOptions {
                            deinterlace_bob,
                            composite_blend: config.md_composite_blend,
                            sprite_limit: config.md_sprite_limit.unwrap_or(true),
                            ym2612_ladder: config.md_ym2612_ladder.unwrap_or(true),
                        },
                    };
                    Ok(Box::new(MdMachine::with_config(md_cfg)))
                }
                #[cfg(not(feature = "sys-md"))]
                {
                    Err(disabled_system_error(SystemId::Md, "sys-md"))
                }
            }
            SystemId::Sms => {
                #[cfg(feature = "sys-sms")]
                {
                    let profile = match config.profile.as_deref() {
                        Some(raw) => SmsProfile::from_slug(raw).ok_or_else(|| {
                            CliError::InvalidArgument(format!(
                                "unknown SMS profile '{raw}' (expected one of: auto, sms-ntsc, sms-pal, sms-japan-fm, game-gear, sg1000)"
                            ))
                        })?,
                        None => match config.region.as_deref() {
                            None => SmsProfile::Auto,
                            Some(raw) => match raw.trim().to_ascii_lowercase().as_str() {
                                "auto" => SmsProfile::Auto,
                                "ntsc" | "ntsc-u" | "us" => SmsProfile::SmsNtsc,
                                "pal" | "eu" => SmsProfile::SmsPal,
                                "ntsc-j" | "jp" | "jpn" | "japan" => SmsProfile::SmsJapanFm,
                                _ => {
                                    return Err(CliError::InvalidArgument(format!(
                                        "unknown SMS region '{raw}' (expected one of: auto, ntsc, pal, ntsc-j)"
                                    )));
                                }
                            },
                        },
                    };
                    let fm_mode = match config.sms_fm_mode.as_deref() {
                        None => SmsFmMode::Auto,
                        Some(raw) => match raw.trim().to_ascii_lowercase().as_str() {
                            "auto" => SmsFmMode::Auto,
                            "on" | "enable" | "enabled" | "true" => SmsFmMode::On,
                            "off" | "disable" | "disabled" | "false" => SmsFmMode::Off,
                            _ => {
                                return Err(CliError::InvalidArgument(format!(
                                    "unknown SMS FM mode '{raw}' (expected one of: auto, on, off)"
                                )));
                            }
                        },
                    };
                    let sms_cfg = SmsConfig {
                        profile,
                        video_options: SmsVideoOptions {
                            fm_mode,
                            sprite_limit: config.sms_sprite_limit.unwrap_or(true),
                            gg_lcd_cc: config.sms_gg_lcd_cc.unwrap_or(true),
                        },
                    };
                    Ok(Box::new(SmsMachine::with_config(sms_cfg)))
                }
                #[cfg(not(feature = "sys-sms"))]
                {
                    Err(disabled_system_error(SystemId::Sms, "sys-sms"))
                }
            }
            SystemId::X68k => {
                #[cfg(feature = "sys-x68k")]
                {
                    let profile = match config.profile.as_deref() {
                        Some(raw) => X68kProfile::from_slug(raw).ok_or_else(|| {
                            CliError::InvalidArgument(format!(
                                "unknown X68k profile '{raw}' (expected one of: x68000-ace, x68000-xvi, x68030)"
                            ))
                        })?,
                        None => X68kProfile::X68000Xvi,
                    };
                    let mut x68k_cfg = X68kConfig::for_profile(profile);
                    if let Some(ram_mb) = config.x68k_ram_mb {
                        if !(2..=12).contains(&ram_mb) {
                            return Err(CliError::InvalidArgument(format!(
                                "invalid X68k RAM size '{ram_mb}' MiB (expected 2..=12)"
                            )));
                        }
                        x68k_cfg.ram_mb = ram_mb;
                    }
                    x68k_cfg.video_options = X68kVideoOptions {
                        text_enabled: config.x68k_text.unwrap_or(true),
                        gvram_enabled: config.x68k_gvram.unwrap_or(true),
                        sprites_enabled: config.x68k_sprites.unwrap_or(true),
                        bg_enabled: config.x68k_bg.unwrap_or(true),
                        extended_sprite_limit: config.x68k_extended_sprites,
                    };
                    Ok(Box::new(X68kMachine::with_config(x68k_cfg)))
                }
                #[cfg(not(feature = "sys-x68k"))]
                {
                    Err(disabled_system_error(SystemId::X68k, "sys-x68k"))
                }
            }
            SystemId::Pc98 => {
                #[cfg(feature = "sys-pc98")]
                {
                    let profile = match config.profile.as_deref() {
                        Some(raw) => Pc98Profile::from_slug(raw).ok_or_else(|| {
                            CliError::InvalidArgument(format!(
                                "unknown PC-98 profile '{raw}' (expected one of: pc9801vm, pc9801vx, pc9821)"
                            ))
                        })?,
                        None => Pc98Profile::Pc9821,
                    };
                    let sound_board = match config.pc98_sound.as_deref() {
                        Some(raw) => Pc98SoundBoard::from_slug(raw).ok_or_else(|| {
                            CliError::InvalidArgument(format!(
                                "unknown PC-98 sound board '{raw}' (expected one of: auto, 26k, 86, 86-cs4231)"
                            ))
                        })?,
                        None => Pc98SoundBoard::Auto,
                    };
                    let pc98_cfg = Pc98Config {
                        profile,
                        sound_board,
                        scanlines_24k: config.pc98_scanlines,
                    };
                    Ok(Box::new(Pc98Machine::with_config(pc98_cfg)))
                }
                #[cfg(not(feature = "sys-pc98"))]
                {
                    Err(disabled_system_error(SystemId::Pc98, "sys-pc98"))
                }
            }
            SystemId::N64 => {
                #[cfg(feature = "sys-n64")]
                {
                    let region = match config.region.as_deref() {
                        None => N64Region::Auto,
                        Some(raw) => match raw.trim().to_ascii_lowercase().as_str() {
                            "auto" => N64Region::Auto,
                            "ntsc" | "ntsc-u" | "ntsc-j" | "us" | "jp" | "60hz" => N64Region::Ntsc,
                            "pal" | "eu" | "europe" | "50hz" => N64Region::Pal,
                            _ => {
                                return Err(CliError::InvalidArgument(format!(
                                    "unknown N64 region '{raw}' (expected one of: auto, ntsc, pal)"
                                )));
                            }
                        },
                    };
                    let scale = match config.n64_scale {
                        None => 1,
                        Some(s @ 1..=4) => s,
                        Some(other) => {
                            return Err(CliError::InvalidArgument(format!(
                                "invalid N64 RDP scale '{other}' (expected 1..=4)"
                            )));
                        }
                    };
                    let rsp_mode = match config.n64_rsp_mode.as_deref() {
                        None => RspMode::Lle,
                        Some(raw) => match raw.trim().to_ascii_lowercase().as_str() {
                            "lle" => RspMode::Lle,
                            "hle" => RspMode::Hle,
                            _ => {
                                return Err(CliError::InvalidArgument(format!(
                                    "unknown N64 RSP mode '{raw}' (expected one of: lle, hle)"
                                )));
                            }
                        },
                    };
                    let rdp_mode = match config.n64_rdp_mode.as_deref() {
                        None => N64RdpMode::WebGpuLle,
                        Some(raw) => match raw.trim().to_ascii_lowercase().as_str() {
                            "webgpu-lle" | "lle" | "compute" => N64RdpMode::WebGpuLle,
                            "hle" => N64RdpMode::Hle,
                            _ => {
                                return Err(CliError::InvalidArgument(format!(
                                    "unknown N64 RDP mode '{raw}' (expected one of: webgpu-lle, hle)"
                                )));
                            }
                        },
                    };
                    let expansion_pak = match config.n64_expansion_pak {
                        Some(v) => v,
                        None => match config.profile.as_deref() {
                            None => true,
                            Some(raw) => match raw.trim().to_ascii_lowercase().as_str() {
                                "8mb" | "8m" | "expansion" | "expansion-pak" | "default" => true,
                                "4mb" | "4m" | "standard" => false,
                                _ => {
                                    return Err(CliError::InvalidArgument(format!(
                                        "unknown N64 profile '{raw}' (expected one of: 8mb, 4mb, expansion, standard)"
                                    )));
                                }
                            },
                        },
                    };
                    let controller_paks = parse_n64_pak_specs(&config.n64_pak)?;
                    if config.native_jit && config.n64_wasm_jit {
                        return Err(CliError::InvalidArgument(String::from(
                            "--native-jit and --n64-wasm-jit cannot be enabled together",
                        )));
                    }
                    let n64_cfg = N64Config {
                        region,
                        rsp_mode,
                        expansion_pak,
                        controller_paks,
                        video: N64VideoOptions {
                            internal_scale: scale,
                            rdp_mode,
                            vi_aa_divot: config.n64_vi_aa_divot.unwrap_or(true),
                            vi_gamma: config.n64_vi_gamma.unwrap_or(true),
                            widescreen_16x9: config.n64_widescreen,
                        },
                        software_rdp_enabled: true,
                        use_wasm_jit: config.n64_wasm_jit,
                    };
                    #[cfg_attr(not(feature = "native-jit"), allow(unused_mut))]
                    let mut machine = N64Machine::with_config(n64_cfg);
                    if config.native_jit {
                        #[cfg(feature = "native-jit")]
                        {
                            machine.set_native_jit_enabled(true);
                        }
                        #[cfg(not(feature = "native-jit"))]
                        {
                            return Err(CliError::InvalidArgument(String::from(
                                "--native-jit is not enabled in this CLI build (recompile with `--features native-jit`)",
                            )));
                        }
                    }
                    Ok(Box::new(machine))
                }
                #[cfg(not(feature = "sys-n64"))]
                {
                    Err(disabled_system_error(SystemId::N64, "sys-n64"))
                }
            }
            SystemId::Dc => {
                #[cfg(feature = "sys-dc")]
                {
                    let (cable, cable_region_hint) = match config.dc_cable.as_deref() {
                        None => (DcCableKind::Vga, None),
                        Some(raw) => match raw.trim().to_ascii_lowercase().as_str() {
                            "vga" => (DcCableKind::Vga, None),
                            "rgb" | "scart" => (DcCableKind::Rgb, None),
                            "composite" | "cvbs" => (DcCableKind::Composite, None),
                            "ntsc" => (DcCableKind::Composite, Some(DcRegion::NtscU)),
                            "pal" => (DcCableKind::Composite, Some(DcRegion::Pal)),
                            _ => {
                                return Err(CliError::InvalidArgument(format!(
                                    "unknown Dreamcast cable '{raw}' (expected one of: vga, ntsc, pal, rgb, composite)"
                                )));
                            }
                        },
                    };
                    let region = match config.region.as_deref() {
                        None => cable_region_hint.unwrap_or(DcRegion::Auto),
                        Some(raw) => match raw.trim().to_ascii_lowercase().as_str() {
                            "auto" => DcRegion::Auto,
                            "ntsc-u" | "ntsc" | "us" | "usa" => DcRegion::NtscU,
                            "ntsc-j" | "jp" | "japan" => DcRegion::NtscJ,
                            "pal" | "eu" | "europe" => DcRegion::Pal,
                            _ => {
                                return Err(CliError::InvalidArgument(format!(
                                    "unknown Dreamcast region '{raw}' (expected one of: auto, ntsc-u, ntsc-j, pal)"
                                )));
                            }
                        },
                    };
                    let scale = match config.dc_scale {
                        None => 1,
                        Some(s @ 1..=4) => s,
                        Some(other) => {
                            return Err(CliError::InvalidArgument(format!(
                                "invalid Dreamcast PVR2 scale '{other}' (expected 1..=4)"
                            )));
                        }
                    };
                    let maple_ports = parse_dc_maple_specs(&config.dc_maple)?;
                    if config.native_jit && config.dc_wasm_jit {
                        return Err(CliError::InvalidArgument(String::from(
                            "--native-jit and --dc-wasm-jit cannot be enabled together",
                        )));
                    }
                    let dc_cfg = DcConfig {
                        region,
                        cable,
                        maple_ports,
                        video: DcVideoOptions {
                            internal_scale: scale,
                            oit_enabled: config.dc_oit.unwrap_or(true),
                            modifier_volumes: config.dc_modifier_volumes.unwrap_or(true),
                            widescreen_16x9: config.dc_widescreen,
                            show_vmu_lcd: config.dc_show_vmu_lcd.unwrap_or(true),
                        },
                        software_3d_enabled: true,
                        use_wasm_jit: config.dc_wasm_jit,
                    };
                    #[cfg_attr(not(feature = "native-jit"), allow(unused_mut))]
                    let mut machine = DcMachine::with_config(dc_cfg);
                    if config.native_jit {
                        #[cfg(feature = "native-jit")]
                        {
                            machine.set_native_jit_enabled(true);
                        }
                        #[cfg(not(feature = "native-jit"))]
                        {
                            return Err(CliError::InvalidArgument(String::from(
                                "--native-jit is not enabled in this CLI build (recompile with `--features native-jit`)",
                            )));
                        }
                    }
                    Ok(Box::new(machine))
                }
                #[cfg(not(feature = "sys-dc"))]
                {
                    Err(disabled_system_error(SystemId::Dc, "sys-dc"))
                }
            }
            SystemId::Saturn => {
                #[cfg(feature = "sys-saturn")]
                {
                    let region = match config.region.as_deref() {
                        None => SaturnRegion::Auto,
                        Some(raw) => match raw.trim().to_ascii_lowercase().as_str() {
                            "auto" => SaturnRegion::Auto,
                            "ntsc-j" | "ntsc_j" | "jp" | "jpn" | "japan" => SaturnRegion::NtscJ,
                            "ntsc-u" | "ntsc_u" | "ntsc" | "us" | "usa" => SaturnRegion::NtscU,
                            "pal" | "eu" | "eur" | "europe" => SaturnRegion::Pal,
                            _ => {
                                return Err(CliError::InvalidArgument(format!(
                                    "unknown Saturn region '{raw}' (expected one of: auto, ntsc-j, ntsc-u, pal)"
                                )));
                            }
                        },
                    };
                    let cart_slot = match config.saturn_cart_slot.as_deref() {
                        None => SaturnCartSlot::Auto,
                        Some(raw) => match raw.trim().to_ascii_lowercase().as_str() {
                            "auto" => SaturnCartSlot::Auto,
                            "none" | "empty" => SaturnCartSlot::None,
                            "ram-1m" | "ram1m" | "1m" | "1mb" => SaturnCartSlot::Ram1M,
                            "ram-4m" | "ram4m" | "4m" | "4mb" => SaturnCartSlot::Ram4M,
                            "bup-512k" | "bup512k" | "512k" => SaturnCartSlot::Bup512K,
                            "bup-4m" | "bup4m" => SaturnCartSlot::Bup4M,
                            "rom" => SaturnCartSlot::Rom,
                            _ => {
                                return Err(CliError::InvalidArgument(format!(
                                    "unknown Saturn cartridge slot '{raw}' (expected one of: auto, none, ram-1m, ram-4m, bup-512k, bup-4m, rom)"
                                )));
                            }
                        },
                    };
                    let pad_mode = match config.saturn_pad_mode.as_deref() {
                        None => SaturnPadMode::Standard6Btn,
                        Some(raw) => match raw.trim().to_ascii_lowercase().as_str() {
                            "standard-6btn" | "standard" | "6btn" | "6button" | "6-button"
                            | "digital" => SaturnPadMode::Standard6Btn,
                            "3d-pad" | "3dpad" | "3d" | "analog" => SaturnPadMode::Pad3D,
                            _ => {
                                return Err(CliError::InvalidArgument(format!(
                                    "unknown Saturn pad mode '{raw}' (expected one of: standard-6btn, 3d-pad)"
                                )));
                            }
                        },
                    };
                    let scale = match config.saturn_scale {
                        None => 1,
                        Some(s @ 1..=4) => s,
                        Some(other) => {
                            return Err(CliError::InvalidArgument(format!(
                                "invalid Saturn VDP1 scale '{other}' (expected 1..=4)"
                            )));
                        }
                    };
                    if config.native_jit && config.saturn_wasm_jit {
                        return Err(CliError::InvalidArgument(String::from(
                            "--native-jit and --saturn-wasm-jit cannot be enabled together",
                        )));
                    }
                    let sat_cfg = SaturnConfig {
                        region,
                        cart_slot,
                        pad_mode,
                        video: SaturnVideoOptions {
                            internal_scale: scale,
                            mesh_smooth_alpha: config.saturn_mesh_smooth.unwrap_or(false),
                            deinterlace_bob: config.saturn_deinterlace_bob.unwrap_or(false),
                        },
                        use_wasm_jit: config.saturn_wasm_jit,
                    };
                    #[cfg_attr(not(feature = "native-jit"), allow(unused_mut))]
                    let mut machine = SaturnMachine::with_config(sat_cfg);
                    if config.native_jit {
                        #[cfg(feature = "native-jit")]
                        {
                            machine.set_native_jit_enabled(true);
                        }
                        #[cfg(not(feature = "native-jit"))]
                        {
                            return Err(CliError::InvalidArgument(String::from(
                                "--native-jit is not enabled in this CLI build (recompile with `--features native-jit`)",
                            )));
                        }
                    }
                    Ok(Box::new(machine))
                }
                #[cfg(not(feature = "sys-saturn"))]
                {
                    Err(disabled_system_error(SystemId::Saturn, "sys-saturn"))
                }
            }
            SystemId::Sega32x => {
                #[cfg(feature = "sys-32x")]
                {
                    let region = match config.region.as_deref() {
                        None => Sega32xRegion::Auto,
                        Some(raw) => match raw.trim().to_ascii_lowercase().as_str() {
                            "auto" | "0" => Sega32xRegion::Auto,
                            "ntsc" | "ntsc-u" | "ntsc_u" | "usa" | "us" | "u" | "1" => {
                                Sega32xRegion::NtscU
                            }
                            "ntsc-j" | "ntsc_j" | "jpn" | "jp" | "japan" | "j" | "2" => {
                                Sega32xRegion::NtscJ
                            }
                            "pal" | "eur" | "eu" | "europe" | "e" | "3" => Sega32xRegion::Pal,
                            _ => {
                                return Err(CliError::InvalidArgument(format!(
                                    "unknown Sega 32X region '{raw}' (expected one of: auto, ntsc-u, ntsc-j, pal)"
                                )));
                            }
                        },
                    };
                    let pad_mode = match config.sega32x_pad_mode.as_deref() {
                        None => Sega32xPadMode::SixButton,
                        Some(raw) => match raw.trim().to_ascii_lowercase().as_str() {
                            "6button" | "6-button" | "6btn" | "6" => Sega32xPadMode::SixButton,
                            "3button" | "3-button" | "3btn" | "3" => Sega32xPadMode::ThreeButton,
                            _ => {
                                return Err(CliError::InvalidArgument(format!(
                                    "unknown Sega 32X pad mode '{raw}' (expected one of: 3button, 6button)"
                                )));
                            }
                        },
                    };
                    if config.native_jit && config.sega32x_wasm_jit {
                        return Err(CliError::InvalidArgument(String::from(
                            "--native-jit and --32x-wasm-jit cannot be enabled together",
                        )));
                    }
                    let cfg_32x = Sega32xConfig {
                        region,
                        pad_mode,
                        video_options: Sega32xVideoOptions {
                            composite_blend: config.sega32x_composite_blend.unwrap_or(false),
                        },
                        use_wasm_jit: config.sega32x_wasm_jit,
                    };
                    #[cfg_attr(not(feature = "native-jit"), allow(unused_mut))]
                    let mut machine = Sega32xMachine::with_config(cfg_32x);
                    if config.native_jit {
                        #[cfg(feature = "native-jit")]
                        {
                            machine.set_use_native_jit(true);
                        }
                        #[cfg(not(feature = "native-jit"))]
                        {
                            return Err(CliError::InvalidArgument(String::from(
                                "--native-jit is not enabled in this CLI build (recompile with `--features native-jit`)",
                            )));
                        }
                    }
                    Ok(Box::new(machine))
                }
                #[cfg(not(feature = "sys-32x"))]
                {
                    Err(disabled_system_error(SystemId::Sega32x, "sys-32x"))
                }
            }
            SystemId::NeoGeo => {
                #[cfg(feature = "sys-neogeo")]
                {
                    let machine_mode =
                        match config.neogeo_mode.as_deref().or(config.profile.as_deref()) {
                            None => NeoGeoMachineMode::Aes,
                            Some(raw) => match raw.trim().to_ascii_lowercase().as_str() {
                                "aes" | "home" | "console" | "0" => NeoGeoMachineMode::Aes,
                                "mvs" | "arcade" | "cabinet" | "1" => NeoGeoMachineMode::Mvs,
                                _ => {
                                    return Err(CliError::InvalidArgument(format!(
                                        "unknown Neo Geo mode '{raw}' (expected one of: aes, mvs)"
                                    )));
                                }
                            },
                        };
                    let region = match config.region.as_deref() {
                        None => NeoGeoRegion::Us,
                        Some(raw) => match raw.trim().to_ascii_lowercase().as_str() {
                            "us" | "usa" | "ntsc" | "ntsc-u" | "ntsc_u" | "u" | "1" => {
                                NeoGeoRegion::Us
                            }
                            "jp" | "jpn" | "japan" | "ntsc-j" | "ntsc_j" | "j" | "0" => {
                                NeoGeoRegion::Jp
                            }
                            "eu" | "eur" | "europe" | "pal" | "e" | "2" => NeoGeoRegion::Eu,
                            _ => {
                                return Err(CliError::InvalidArgument(format!(
                                    "unknown Neo Geo region '{raw}' (expected one of: us, jp, eu)"
                                )));
                            }
                        },
                    };
                    let bios_mode = match config.neogeo_bios_mode.as_deref() {
                        None => NeoGeoBiosMode::Auto,
                        Some(raw) => match raw.trim().to_ascii_lowercase().as_str() {
                            "auto" | "0" => NeoGeoBiosMode::Auto,
                            "hle" | "clean-room" | "1" => NeoGeoBiosMode::Hle,
                            "bios" | "byo" | "rom" | "2" => NeoGeoBiosMode::Bios,
                            _ => {
                                return Err(CliError::InvalidArgument(format!(
                                    "unknown Neo Geo BIOS mode '{raw}' (expected one of: auto, hle, bios)"
                                )));
                            }
                        },
                    };
                    let ng_cfg = NeoGeoConfig {
                        machine_mode,
                        region,
                        crop_overscan: config.neogeo_crop_overscan.unwrap_or(false),
                        sprite_limit: config.neogeo_sprite_limit.unwrap_or(true),
                        bios_mode,
                        dip_switches: config.neogeo_dip_switches.unwrap_or(0x00),
                    };
                    Ok(Box::new(NeoGeoMachine::with_config(ng_cfg)))
                }
                #[cfg(not(feature = "sys-neogeo"))]
                {
                    Err(disabled_system_error(SystemId::NeoGeo, "sys-neogeo"))
                }
            }
            SystemId::Cps => {
                #[cfg(feature = "sys-cps")]
                {
                    let board = match config.cps_board.as_deref().or(config.profile.as_deref()) {
                        None => CpsBoardProfile::Auto,
                        Some(raw) => match raw.trim().to_ascii_lowercase().as_str() {
                            "auto" | "0" => CpsBoardProfile::Auto,
                            "cps1" | "cps-1" | "cps_1" | "1" => CpsBoardProfile::Cps1,
                            "cps1-qsound" | "cps1_qsound" | "cps1qsound" | "qsound" | "dash"
                            | "cps-1-qsound" | "2" => CpsBoardProfile::Cps1Qsound,
                            "cps2" | "cps-2" | "cps_2" | "3" => CpsBoardProfile::Cps2,
                            _ => {
                                return Err(CliError::InvalidArgument(format!(
                                    "unknown CPS board '{raw}' (expected one of: auto, cps1, cps1-qsound, cps2)"
                                )));
                            }
                        },
                    };
                    let rotation = match config.cps_rotation.as_deref() {
                        None => CpsRotation::Normal,
                        Some(raw) => match raw.trim().to_ascii_lowercase().as_str() {
                            "normal" | "0" | "landscape" | "yoko" => CpsRotation::Normal,
                            "tate-cw" | "tate_cw" | "cw" | "90" | "tate" | "tate90" => {
                                CpsRotation::TateCw
                            }
                            "tate-ccw" | "tate_ccw" | "ccw" | "270" | "-90" | "tate270" => {
                                CpsRotation::TateCcw
                            }
                            _ => {
                                return Err(CliError::InvalidArgument(format!(
                                    "unknown CPS rotation '{raw}' (expected one of: normal, tate-cw, tate-ccw)"
                                )));
                            }
                        },
                    };
                    let players = match config.cps_players {
                        None | Some(2) => 2,
                        Some(4) => 4,
                        Some(other) => {
                            return Err(CliError::InvalidArgument(format!(
                                "invalid CPS player count '{other}' (expected 2 or 4)"
                            )));
                        }
                    };
                    let region = match config.region.as_deref() {
                        None => CpsRegion::Us,
                        Some(raw) => match raw.trim().to_ascii_lowercase().as_str() {
                            "us" | "usa" | "ntsc" | "ntsc-u" | "ntsc_u" | "world" | "u" | "0" => {
                                CpsRegion::Us
                            }
                            "jp" | "jpn" | "japan" | "ntsc-j" | "ntsc_j" | "j" | "1" => {
                                CpsRegion::Jp
                            }
                            "eu" | "eur" | "europe" | "pal" | "e" | "2" => CpsRegion::Eu,
                            _ => {
                                return Err(CliError::InvalidArgument(format!(
                                    "unknown CPS region '{raw}' (expected one of: us, jp, eu)"
                                )));
                            }
                        },
                    };
                    let (dip_a, dip_b, dip_c) = match config.cps_dips.as_deref() {
                        None => (0xFF, 0xFF, 0xFF),
                        Some(raw) => parse_cps_dips(raw)?,
                    };
                    let cps_cfg = CpsConfig {
                        board,
                        rotation,
                        tate_rotate_controls: config.cps_tate_rotate_controls.unwrap_or(true),
                        players,
                        region,
                        qsound_echo: config.cps_qsound_echo.unwrap_or(true),
                        dip_a,
                        dip_b,
                        dip_c,
                    };
                    Ok(Box::new(CpsMachine::with_config(cps_cfg)))
                }
                #[cfg(not(feature = "sys-cps"))]
                {
                    Err(disabled_system_error(SystemId::Cps, "sys-cps"))
                }
            }
            SystemId::Ws => {
                #[cfg(feature = "sys-ws")]
                {
                    let model = match config.profile.as_deref() {
                        None => WsModel::Auto,
                        Some(raw) => match raw.trim().to_ascii_lowercase().as_str() {
                            "auto" => WsModel::Auto,
                            "mono" | "ws" => WsModel::Mono,
                            "color" | "wsc" => WsModel::Color,
                            "swancrystal" | "swan-crystal" | "crystal" | "sc" => {
                                WsModel::SwanCrystal
                            }
                            _ => {
                                return Err(CliError::InvalidArgument(format!(
                                    "unknown WonderSwan model '{raw}' (expected one of: auto, mono, color, swancrystal)"
                                )));
                            }
                        },
                    };
                    let orientation = match config.ws_orientation.as_deref() {
                        None => WsOrientation::Auto,
                        Some(raw) => match raw.trim().to_ascii_lowercase().as_str() {
                            "auto" => WsOrientation::Auto,
                            "horizontal" | "horiz" | "landscape" => WsOrientation::Horizontal,
                            "vertical" | "vert" | "tate" | "portrait" => WsOrientation::Vertical,
                            _ => {
                                return Err(CliError::InvalidArgument(format!(
                                    "unknown WonderSwan orientation '{raw}' (expected one of: auto, horizontal, vertical)"
                                )));
                            }
                        },
                    };
                    let mono_palette = match config.ws_mono_palette.as_deref() {
                        None => WsMonoPalette::Classic,
                        Some(raw) => match raw.trim().to_ascii_lowercase().as_str() {
                            "classic" | "green" => WsMonoPalette::Classic,
                            "grayscale" | "greyscale" | "gray" | "grey" => WsMonoPalette::Grayscale,
                            "amber" => WsMonoPalette::Amber,
                            _ => {
                                return Err(CliError::InvalidArgument(format!(
                                    "unknown WonderSwan mono palette '{raw}' (expected one of: classic, grayscale, amber)"
                                )));
                            }
                        },
                    };
                    let ws_cfg = WsConfig {
                        model,
                        orientation,
                        auto_rotate_controls: config.ws_auto_rotate_controls.unwrap_or(true),
                        lcd_color_correction: config.ws_lcd_color_correction.unwrap_or(true),
                        lcd_persistence: config.ws_lcd_persistence.unwrap_or(false),
                        mono_palette,
                    };
                    Ok(Box::new(WsMachine::with_config(ws_cfg)))
                }
                #[cfg(not(feature = "sys-ws"))]
                {
                    Err(disabled_system_error(SystemId::Ws, "sys-ws"))
                }
            }
            SystemId::Ngp => {
                #[cfg(feature = "sys-ngp")]
                {
                    let model = match config.profile.as_deref() {
                        None => NgpModel::Auto,
                        Some(raw) => match raw.trim().to_ascii_lowercase().as_str() {
                            "auto" | "0" => NgpModel::Auto,
                            "mono" | "k1ge" | "1" => NgpModel::Mono,
                            "color" | "ngpc" | "k2ge" | "2" => NgpModel::Color,
                            _ => {
                                return Err(CliError::InvalidArgument(format!(
                                    "unknown Neo Geo Pocket model '{raw}' (expected one of: auto, mono, color)"
                                )));
                            }
                        },
                    };
                    let language = match config.ngp_language.as_deref() {
                        None => NgpLanguage::En,
                        Some(raw) => match raw.trim().to_ascii_lowercase().as_str() {
                            "en" | "eng" | "english" | "1" => NgpLanguage::En,
                            "jp" | "jpn" | "japan" | "japanese" | "0" => NgpLanguage::Jp,
                            _ => {
                                return Err(CliError::InvalidArgument(format!(
                                    "unknown Neo Geo Pocket language '{raw}' (expected one of: en, jp)"
                                )));
                            }
                        },
                    };
                    let mono_palette = match config.ngp_mono_palette.as_deref() {
                        None => NgpMonoPalette::Grayscale,
                        Some(raw) => match raw.trim().to_ascii_lowercase().as_str() {
                            "grayscale" | "greyscale" | "gray" | "grey" | "0" => {
                                NgpMonoPalette::Grayscale
                            }
                            "k1ge-green" | "green" | "1" => NgpMonoPalette::K1geGreen,
                            "k1ge-amber" | "amber" | "2" => NgpMonoPalette::K1geAmber,
                            "k1ge-red" | "red" | "3" => NgpMonoPalette::K1geRed,
                            _ => {
                                return Err(CliError::InvalidArgument(format!(
                                    "unknown Neo Geo Pocket mono palette '{raw}' (expected one of: grayscale, k1ge-green, k1ge-amber, k1ge-red)"
                                )));
                            }
                        },
                    };
                    let bios_mode = match config.ngp_bios_mode.as_deref() {
                        None => NgpBiosMode::Auto,
                        Some(raw) => match raw.trim().to_ascii_lowercase().as_str() {
                            "auto" | "0" => NgpBiosMode::Auto,
                            "hle" | "1" => NgpBiosMode::Hle,
                            "bios" | "byo" | "2" => NgpBiosMode::Bios,
                            _ => {
                                return Err(CliError::InvalidArgument(format!(
                                    "unknown Neo Geo Pocket BIOS mode '{raw}' (expected one of: auto, hle, bios)"
                                )));
                            }
                        },
                    };
                    let ngp_cfg = NgpConfig {
                        model,
                        language,
                        lcd_color_correction: config.ngp_lcd_color_correction.unwrap_or(true),
                        mono_palette,
                        bios_mode,
                    };
                    Ok(Box::new(NgpMachine::with_config(ngp_cfg)))
                }
                #[cfg(not(feature = "sys-ngp"))]
                {
                    Err(disabled_system_error(SystemId::Ngp, "sys-ngp"))
                }
            }
            SystemId::Vb => {
                #[cfg(feature = "sys-vb")]
                {
                    let stereo_mode = match config.vb_stereo_mode.as_deref() {
                        None => VbStereoMode::AnaglyphRedCyan,
                        Some(raw) => VbStereoMode::try_from_slug(raw).ok_or_else(|| {
                            CliError::InvalidArgument(format!(
                                "unknown Virtual Boy stereo mode '{raw}' (expected one of: anaglyph-red-cyan, 2d-red, 2d-grayscale, sbs-3d, anaglyph-red-blue)"
                            ))
                        })?,
                    };
                    let eye_select = match config.vb_eye_select.as_deref() {
                        None => VbEyeSelect::Left,
                        Some(raw) => VbEyeSelect::try_from_slug(raw).ok_or_else(|| {
                            CliError::InvalidArgument(format!(
                                "unknown Virtual Boy eye select '{raw}' (expected one of: left, right)"
                            ))
                        })?,
                    };
                    let anaglyph_ghosting = match config.vb_anaglyph_ghosting {
                        None => 0,
                        Some(v) if v <= 100 => v,
                        Some(other) => {
                            return Err(CliError::InvalidArgument(format!(
                                "invalid Virtual Boy anaglyph ghosting '{other}' (expected 0..=100)"
                            )));
                        }
                    };
                    let parallax_scale = match config.vb_parallax_scale {
                        None => 100,
                        Some(v) if v <= 200 => v,
                        Some(other) => {
                            return Err(CliError::InvalidArgument(format!(
                                "invalid Virtual Boy parallax scale '{other}' (expected 0..=200)"
                            )));
                        }
                    };
                    let vb_cfg = VbConfig {
                        stereo_mode,
                        eye_select,
                        anaglyph_ghosting,
                        parallax_scale,
                    };
                    Ok(Box::new(VbMachine::with_config(vb_cfg)))
                }
                #[cfg(not(feature = "sys-vb"))]
                {
                    Err(disabled_system_error(SystemId::Vb, "sys-vb"))
                }
            }
            SystemId::Dos => {
                #[cfg(feature = "sys-dos")]
                {
                    let profile = match config.profile.as_deref() {
                        None => DosProfile::Pc386Dx,
                        Some(raw) => DosProfile::from_slug(raw).ok_or_else(|| {
                            CliError::InvalidArgument(format!(
                                "unknown DOS profile '{raw}' (expected one of: pcxt8086, pcat286, pc386dx)"
                            ))
                        })?,
                    };
                    let ram_mb = match config.dos_ram_mb {
                        None => profile.default_ram_mb(),
                        Some(v @ 1..=64) => profile.clamp_ram_mb(v),
                        Some(other) => {
                            return Err(CliError::InvalidArgument(format!(
                                "invalid DOS RAM size '{other}' MiB (expected 1..=64)"
                            )));
                        }
                    };
                    if config.native_jit && config.dos_wasm_jit {
                        return Err(CliError::InvalidArgument(String::from(
                            "--native-jit and --dos-wasm-jit cannot be enabled together",
                        )));
                    }
                    let dos_cfg = DosConfig {
                        profile,
                        ram_mb,
                        cga_composite: config.dos_cga_composite.unwrap_or(false),
                        use_wasm_jit: config.dos_wasm_jit,
                    };
                    let mut machine = DosMachine::with_config(dos_cfg);
                    if let Some(case_name) = config.smoke_case.as_deref() {
                        if let Some(case) = DosSmokeCase::from_name(case_name) {
                            machine.load_smoke_case(case);
                        }
                    }
                    if config.native_jit {
                        #[cfg(feature = "native-jit")]
                        {
                            machine.set_native_jit_enabled(true);
                        }
                        #[cfg(not(feature = "native-jit"))]
                        {
                            return Err(CliError::InvalidArgument(String::from(
                                "--native-jit is not enabled in this CLI build (recompile with `--features native-jit`)",
                            )));
                        }
                    }
                    Ok(Box::new(DosCliMachine(machine)))
                }
                #[cfg(not(feature = "sys-dos"))]
                {
                    Err(disabled_system_error(SystemId::Dos, "sys-dos"))
                }
            }
            SystemId::FmTowns => {
                #[cfg(feature = "sys-fmtowns")]
                {
                    let profile = match config.profile.as_deref() {
                        None => FmTownsProfile::FmTowns33,
                        Some(raw) => FmTownsProfile::from_slug(raw).ok_or_else(|| {
                            CliError::InvalidArgument(format!(
                                "unknown FM Towns profile '{raw}' (expected one of: fmtowns16, fmtowns20, fmtowns33)"
                            ))
                        })?,
                    };
                    let ram_mb = match config.fmtowns_ram_mb {
                        None => profile.default_ram_mb(),
                        Some(v @ 2..=32) => profile.clamp_ram_mb(v),
                        Some(other) => {
                            return Err(CliError::InvalidArgument(format!(
                                "invalid FM Towns RAM size '{other}' MiB (expected 2..=32)"
                            )));
                        }
                    };
                    let scanline_mode = match config.fmtowns_scanlines.as_deref() {
                        None => FmTownsScanlineMode::Off,
                        Some(raw) => match raw.trim().to_ascii_lowercase().as_str() {
                            "off" | "none" | "0" => FmTownsScanlineMode::Off,
                            "15khz" | "15k" => FmTownsScanlineMode::Khz15,
                            "31khz" | "31k" => FmTownsScanlineMode::Khz31,
                            _ => {
                                return Err(CliError::InvalidArgument(format!(
                                    "unknown FM Towns scanline mode '{raw}' (expected one of: off, 15khz, 31khz)"
                                )));
                            }
                        },
                    };
                    if config.native_jit && config.fmtowns_wasm_jit {
                        return Err(CliError::InvalidArgument(String::from(
                            "--native-jit and --fmtowns-wasm-jit cannot be enabled together",
                        )));
                    }
                    let ft_cfg = FmTownsConfig {
                        profile,
                        ram_mb,
                        scanline_mode,
                        use_wasm_jit: config.fmtowns_wasm_jit,
                    };
                    let smoke_scenario = config
                        .smoke_case
                        .as_deref()
                        .and_then(parse_fmtowns_smoke_scenario);
                    #[cfg_attr(not(feature = "native-jit"), allow(unused_mut))]
                    let mut machine = if let Some(scenario) = smoke_scenario {
                        FmTownsMachine::with_smoke_scenario(ft_cfg, scenario)
                    } else {
                        FmTownsMachine::with_config(ft_cfg)
                    };
                    if config.native_jit {
                        #[cfg(feature = "native-jit")]
                        {
                            machine.set_native_jit_enabled(true);
                        }
                        #[cfg(not(feature = "native-jit"))]
                        {
                            return Err(CliError::InvalidArgument(String::from(
                                "--native-jit is not enabled in this CLI build (recompile with `--features native-jit`)",
                            )));
                        }
                    }
                    Ok(Box::new(FmTownsCliMachine(machine)))
                }
                #[cfg(not(feature = "sys-fmtowns"))]
                {
                    Err(disabled_system_error(SystemId::FmTowns, "sys-fmtowns"))
                }
            }
            SystemId::Mcd => {
                #[cfg(feature = "sys-mcd")]
                {
                    let region = match config.region.as_deref() {
                        None => McdRegion::Auto,
                        Some(raw) => match raw.trim().to_ascii_lowercase().as_str() {
                            "auto" | "0" => McdRegion::Auto,
                            "us" | "usa" | "ntsc" | "ntsc-u" | "ntsc_u" | "1" => McdRegion::Us,
                            "jp" | "jpn" | "japan" | "ntsc-j" | "ntsc_j" | "2" => McdRegion::Jp,
                            "eu" | "eur" | "europe" | "pal" | "3" => McdRegion::Eu,
                            _ => {
                                return Err(CliError::InvalidArgument(format!(
                                    "unknown Mega-CD region '{raw}' (expected one of: auto, us, jp, eu)"
                                )));
                            }
                        },
                    };
                    let pad_mode = match config.mcd_pad_mode.as_deref() {
                        None => McdPadMode::SixButton,
                        Some(raw) => match raw.trim().to_ascii_lowercase().as_str() {
                            "3-button" | "3button" | "3btn" | "3" => McdPadMode::ThreeButton,
                            "6-button" | "6button" | "6btn" | "6" => McdPadMode::SixButton,
                            _ => {
                                return Err(CliError::InvalidArgument(format!(
                                    "unknown Mega-CD pad mode '{raw}' (expected one of: 3-button, 6-button)"
                                )));
                            }
                        },
                    };
                    let deinterlace_bob = match config.mcd_deinterlace.as_deref() {
                        None => false,
                        Some(raw) => match raw.trim().to_ascii_lowercase().as_str() {
                            "weave" | "0" => McdDeinterlaceMode::Weave.is_bob(),
                            "bob" | "1" => McdDeinterlaceMode::Bob.is_bob(),
                            _ => {
                                return Err(CliError::InvalidArgument(format!(
                                    "unknown Mega-CD deinterlace mode '{raw}' (expected one of: weave, bob)"
                                )));
                            }
                        },
                    };
                    let mcd_cfg = McdConfig {
                        region,
                        pad_mode,
                        video_options: McdVideoOptions {
                            deinterlace_bob,
                            composite_blend: config.mcd_composite_blend.unwrap_or(false),
                        },
                        bram_cart_enabled: config.mcd_bram_cart.unwrap_or(true),
                    };
                    let machine = if let Some(case) = config
                        .smoke_case
                        .as_deref()
                        .and_then(McdSmokeCase::from_suite_name)
                    {
                        McdMachine::with_smoke_case(mcd_cfg, case)
                    } else {
                        McdMachine::with_config(mcd_cfg)
                    };
                    Ok(Box::new(machine))
                }
                #[cfg(not(feature = "sys-mcd"))]
                {
                    Err(disabled_system_error(SystemId::Mcd, "sys-mcd"))
                }
            }
            SystemId::C64 => {
                #[cfg(feature = "sys-c64")]
                {
                    let region = match config.region.as_deref() {
                        None => C64Region::Pal,
                        Some(raw) => match raw.trim().to_ascii_lowercase().as_str() {
                            "pal" | "6569" | "eu" | "50hz" => C64Region::Pal,
                            "ntsc" | "6567" | "6567r8" | "us" | "60hz" => C64Region::Ntsc,
                            _ => {
                                return Err(CliError::InvalidArgument(format!(
                                    "unknown C64 region '{raw}' (expected one of: pal, ntsc)"
                                )));
                            }
                        },
                    };
                    let sid_model = match config.c64_sid_model.as_deref() {
                        None => SidModel::Mos6581,
                        Some(raw) => match raw.trim().to_ascii_lowercase().as_str() {
                            "6581" | "mos6581" => SidModel::Mos6581,
                            "8580" | "mos8580" | "8580r5" => SidModel::Mos8580,
                            _ => {
                                return Err(CliError::InvalidArgument(format!(
                                    "unknown C64 SID model '{raw}' (expected one of: 6581, 8580)"
                                )));
                            }
                        },
                    };
                    let c64_cfg = C64Config {
                        region,
                        sid_model,
                        digi_boost: config.c64_digi_boost.unwrap_or(false),
                        show_borders: config.c64_show_borders.unwrap_or(true),
                        joy_swap: config.c64_joy_swap.unwrap_or(false),
                        mouse_1351: config.c64_mouse_1351.unwrap_or(false),
                        true_drive_1541: config.c64_true_drive_1541.unwrap_or(false),
                    };
                    let machine = if let Some(scenario) = config
                        .smoke_case
                        .as_deref()
                        .and_then(C64SmokeScenario::from_case_name)
                    {
                        C64Machine::with_smoke_scenario(c64_cfg, scenario)
                    } else {
                        C64Machine::with_config(c64_cfg)
                    };
                    Ok(Box::new(machine))
                }
                #[cfg(not(feature = "sys-c64"))]
                {
                    Err(disabled_system_error(SystemId::C64, "sys-c64"))
                }
            }
            SystemId::Amiga => {
                #[cfg(feature = "sys-amiga")]
                {
                    let model = match config.profile.as_deref() {
                        None => AmigaModel::Amiga500,
                        Some(raw) => AmigaModel::from_slug(raw).ok_or_else(|| {
                            CliError::InvalidArgument(format!(
                                "unknown Amiga profile '{raw}' (expected one of: a500, a1200)"
                            ))
                        })?,
                    };
                    let region = match config.region.as_deref() {
                        None => AmigaRegion::Pal,
                        Some(raw) => match raw.trim().to_ascii_lowercase().as_str() {
                            "pal" | "eu" | "50hz" => AmigaRegion::Pal,
                            "ntsc" | "us" | "60hz" => AmigaRegion::Ntsc,
                            _ => {
                                return Err(CliError::InvalidArgument(format!(
                                    "unknown Amiga region '{raw}' (expected one of: pal, ntsc)"
                                )));
                            }
                        },
                    };
                    let chip_ram_kb = match config.amiga_chip_ram_kb {
                        None => model.default_chip_ram_kb(),
                        Some(v @ (512 | 1024 | 2048)) => v,
                        Some(other) => {
                            return Err(CliError::InvalidArgument(format!(
                                "invalid Amiga Chip RAM '{other}' KiB (expected 512, 1024, or 2048)"
                            )));
                        }
                    };
                    let slow_ram_kb = match config.amiga_slow_ram_kb {
                        None => model.default_slow_ram_kb(),
                        Some(v @ (0 | 512)) => v,
                        Some(other) => {
                            return Err(CliError::InvalidArgument(format!(
                                "invalid Amiga Slow RAM '{other}' KiB (expected 0 or 512)"
                            )));
                        }
                    };
                    let fast_ram_mb = match config.amiga_fast_ram_mb {
                        None => model.default_fast_ram_mb(),
                        Some(v @ (0 | 2 | 4 | 8)) => v,
                        Some(other) => {
                            return Err(CliError::InvalidArgument(format!(
                                "invalid Amiga Fast RAM '{other}' MiB (expected 0, 2, 4, or 8)"
                            )));
                        }
                    };
                    let deinterlace = match config.amiga_deinterlace.as_deref() {
                        None => AmigaDeinterlaceMode::Weave,
                        Some(raw) => match raw.trim().to_ascii_lowercase().as_str() {
                            "weave" | "0" => AmigaDeinterlaceMode::Weave,
                            "bob" | "1" => AmigaDeinterlaceMode::Bob,
                            _ => {
                                return Err(CliError::InvalidArgument(format!(
                                    "unknown Amiga deinterlace mode '{raw}' (expected one of: weave, bob)"
                                )));
                            }
                        },
                    };
                    let audio_filter = match config.amiga_audio_filter.as_deref() {
                        None => AmigaAudioFilterMode::Auto,
                        Some(raw) => match raw.trim().to_ascii_lowercase().as_str() {
                            "auto" => AmigaAudioFilterMode::Auto,
                            "on" | "1" | "true" => AmigaAudioFilterMode::On,
                            "off" | "0" | "false" => AmigaAudioFilterMode::Off,
                            _ => {
                                return Err(CliError::InvalidArgument(format!(
                                    "unknown Amiga audio filter '{raw}' (expected one of: auto, on, off)"
                                )));
                            }
                        },
                    };
                    let stereo_separation = match config.amiga_stereo_sep {
                        None => 70,
                        Some(v @ 0..=100) => v,
                        Some(other) => {
                            return Err(CliError::InvalidArgument(format!(
                                "invalid Amiga stereo separation '{other}' (expected 0..=100)"
                            )));
                        }
                    };
                    let amiga_cfg = AmigaConfig {
                        model,
                        region,
                        chip_ram_kb,
                        slow_ram_kb,
                        fast_ram_mb,
                        deinterlace,
                        audio_filter,
                        stereo_separation,
                        floppy_turbo: config.amiga_floppy_turbo.unwrap_or(false),
                        cd32_pad: config.amiga_cd32_pad.unwrap_or(false),
                    }
                    .normalized();
                    let mut machine = AmigaMachine::with_config(amiga_cfg);
                    if let Some(scenario) = config
                        .smoke_case
                        .as_deref()
                        .and_then(AmigaSmokeScenario::from_case_name)
                    {
                        machine.load_smoke_scenario(scenario)?;
                        let _ = machine.set_config(amiga_cfg);
                    }
                    Ok(Box::new(machine))
                }
                #[cfg(not(feature = "sys-amiga"))]
                {
                    Err(disabled_system_error(SystemId::Amiga, "sys-amiga"))
                }
            }
            SystemId::Coleco => {
                #[cfg(feature = "sys-coleco")]
                {
                    let region = match config.region.as_deref() {
                        None => ColecoRegion::Ntsc,
                        Some(raw) => match raw.trim().to_ascii_lowercase().as_str() {
                            "ntsc" | "60hz" | "0" => ColecoRegion::Ntsc,
                            "pal" | "50hz" | "1" => ColecoRegion::Pal,
                            _ => {
                                return Err(CliError::InvalidArgument(format!(
                                    "unknown ColecoVision region '{raw}' (expected one of: ntsc, pal)"
                                )));
                            }
                        },
                    };
                    let bios_mode = match config.coleco_bios_mode.as_deref() {
                        None => ColecoBiosMode::Auto,
                        Some(raw) => match raw.trim().to_ascii_lowercase().as_str() {
                            "auto" | "0" => ColecoBiosMode::Auto,
                            "hle" | "1" => ColecoBiosMode::Hle,
                            "bios" | "byo" | "os7" | "2" => ColecoBiosMode::Bios,
                            _ => {
                                return Err(CliError::InvalidArgument(format!(
                                    "unknown ColecoVision BIOS mode '{raw}' (expected one of: auto, hle, bios)"
                                )));
                            }
                        },
                    };
                    let controller = match config.coleco_controller.as_deref() {
                        None => ColecoControllerMode::Standard,
                        Some(raw) => match raw.trim().to_ascii_lowercase().as_str() {
                            "standard" | "0" => ColecoControllerMode::Standard,
                            "super-action" | "superaction" | "sa" | "1" => {
                                ColecoControllerMode::SuperAction
                            }
                            "roller" | "spinner" | "trackball" | "2" => {
                                ColecoControllerMode::Roller
                            }
                            _ => {
                                return Err(CliError::InvalidArgument(format!(
                                    "unknown ColecoVision controller '{raw}' (expected one of: standard, super-action, roller)"
                                )));
                            }
                        },
                    };
                    let coleco_cfg = ColecoConfig {
                        region,
                        sgm: config.coleco_sgm.unwrap_or(false),
                        sprite_limit: config.coleco_sprite_limit.unwrap_or(true),
                        overscan_border: config.coleco_overscan_border.unwrap_or(false),
                        bios_mode,
                        controller,
                    };
                    let machine = if let Some(scenario) = config
                        .smoke_case
                        .as_deref()
                        .and_then(ColecoSmokeScenario::from_case_name)
                    {
                        ColecoMachine::with_smoke_scenario(coleco_cfg, scenario)
                    } else {
                        ColecoMachine::with_config(coleco_cfg)
                    };
                    Ok(Box::new(machine))
                }
                #[cfg(not(feature = "sys-coleco"))]
                {
                    Err(disabled_system_error(SystemId::Coleco, "sys-coleco"))
                }
            }
            SystemId::Atari => {
                #[cfg(feature = "sys-atari")]
                {
                    let model = match config.atari_model.as_deref().or(config.profile.as_deref()) {
                        None => AtariModel::Auto,
                        Some(raw) => match raw.trim().to_ascii_lowercase().as_str() {
                            "auto" => AtariModel::Auto,
                            "atari2600" | "atari-2600" | "2600" | "vcs" => AtariModel::Atari2600,
                            "atari7800" | "atari-7800" | "7800" | "prosystem" => {
                                AtariModel::Atari7800
                            }
                            _ => {
                                return Err(CliError::InvalidArgument(format!(
                                    "unknown Atari model '{raw}' (expected one of: auto, atari2600, atari7800)"
                                )));
                            }
                        },
                    };
                    let region = match config.region.as_deref() {
                        None => AtariRegion::Ntsc,
                        Some(raw) => match raw.trim().to_ascii_lowercase().as_str() {
                            "ntsc" | "60hz" => AtariRegion::Ntsc,
                            "pal" | "50hz" => AtariRegion::Pal,
                            _ => {
                                return Err(CliError::InvalidArgument(format!(
                                    "unknown Atari region '{raw}' (expected one of: ntsc, pal)"
                                )));
                            }
                        },
                    };
                    let controller = match config.atari_controller.as_deref() {
                        None => AtariController::Joystick,
                        Some(raw) => match raw.trim().to_ascii_lowercase().as_str() {
                            "joystick" | "cx40" => AtariController::Joystick,
                            "paddle" | "paddles" => AtariController::Paddle,
                            "proline" | "pro-line" | "7800" | "2button" => AtariController::ProLine,
                            _ => {
                                return Err(CliError::InvalidArgument(format!(
                                    "unknown Atari controller '{raw}' (expected one of: joystick, paddle, proline)"
                                )));
                            }
                        },
                    };
                    let pokey = match config.atari_pokey.as_deref() {
                        None => AtariPokeyMode::Auto,
                        Some(raw) => match raw.trim().to_ascii_lowercase().as_str() {
                            "auto" => AtariPokeyMode::Auto,
                            "off" | "none" => AtariPokeyMode::Off,
                            "4000" | "$4000" => AtariPokeyMode::Addr4000,
                            "0450" | "450" | "$0450" => AtariPokeyMode::Addr0450,
                            _ => {
                                return Err(CliError::InvalidArgument(format!(
                                    "unknown Atari POKEY mode '{raw}' (expected one of: auto, off, 4000, 0450)"
                                )));
                            }
                        },
                    };
                    let atari_cfg = AtariConfig {
                        model,
                        region,
                        phosphor_blend: config.atari_phosphor_blend.unwrap_or(false),
                        artifact_colors: config.atari_artifact_colors.unwrap_or(false),
                        controller,
                        pokey,
                        hsc_enabled: config.atari_hsc.unwrap_or(true),
                    };
                    let machine = if let Some(scenario) = config
                        .smoke_case
                        .as_deref()
                        .and_then(AtariSmokeScenario::from_case_name)
                    {
                        AtariMachine::with_smoke_scenario(atari_cfg, scenario)
                    } else {
                        AtariMachine::with_config(atari_cfg)
                    };
                    Ok(Box::new(machine))
                }
                #[cfg(not(feature = "sys-atari"))]
                {
                    Err(disabled_system_error(SystemId::Atari, "sys-atari"))
                }
            }
            SystemId::Lynx => {
                #[cfg(feature = "sys-lynx")]
                {
                    let model = match config.lynx_model.as_deref().or(config.profile.as_deref()) {
                        None => LynxModel::Lynx2,
                        Some(raw) => match raw.trim().to_ascii_lowercase().as_str() {
                            "lynx1" | "lynx-1" | "lynx-i" | "mono" | "1" => LynxModel::Lynx1,
                            "lynx2" | "lynx-2" | "lynx-ii" | "stereo" | "2" => LynxModel::Lynx2,
                            _ => {
                                return Err(CliError::InvalidArgument(format!(
                                    "unknown Atari Lynx model '{raw}' (expected one of: lynx1, lynx2)"
                                )));
                            }
                        },
                    };
                    let orientation = match config.lynx_orientation.as_deref() {
                        None => LynxOrientation::Auto,
                        Some(raw) => match raw.trim().to_ascii_lowercase().as_str() {
                            "auto" => LynxOrientation::Auto,
                            "normal" | "landscape" | "horizontal" | "none" | "0" => {
                                LynxOrientation::Normal
                            }
                            "left-90" | "left90" | "left" | "ccw" | "270" => {
                                LynxOrientation::Left90
                            }
                            "right-90" | "right90" | "right" | "cw" | "90" => {
                                LynxOrientation::Right90
                            }
                            _ => {
                                return Err(CliError::InvalidArgument(format!(
                                    "unknown Atari Lynx orientation '{raw}' (expected one of: auto, normal, left-90, right-90)"
                                )));
                            }
                        },
                    };
                    let bios_mode = match config.lynx_bios_mode.as_deref() {
                        None => LynxBiosMode::Auto,
                        Some(raw) => match raw.trim().to_ascii_lowercase().as_str() {
                            "auto" => LynxBiosMode::Auto,
                            "hle" | "clean-room" => LynxBiosMode::Hle,
                            "bios" | "rom" | "byo" => LynxBiosMode::Bios,
                            _ => {
                                return Err(CliError::InvalidArgument(format!(
                                    "unknown Atari Lynx BIOS mode '{raw}' (expected one of: auto, hle, bios)"
                                )));
                            }
                        },
                    };
                    let lynx_cfg = LynxConfig {
                        model,
                        orientation,
                        auto_rotate_controls: config.lynx_auto_rotate_controls.unwrap_or(true),
                        lcd_color_correction: config.lynx_lcd_color_correction.unwrap_or(true),
                        lcd_grid: config.lynx_lcd_grid.unwrap_or(false),
                        bios_mode,
                    };
                    let machine = if let Some(scenario) = config
                        .smoke_case
                        .as_deref()
                        .and_then(LynxSmokeScenario::from_case_name)
                    {
                        LynxMachine::with_smoke_scenario(lynx_cfg, scenario)
                    } else {
                        LynxMachine::with_config(lynx_cfg)
                    };
                    Ok(Box::new(machine))
                }
                #[cfg(not(feature = "sys-lynx"))]
                {
                    Err(disabled_system_error(SystemId::Lynx, "sys-lynx"))
                }
            }
        }
    }
}

#[cfg(feature = "sys-fmtowns")]
fn parse_fmtowns_smoke_scenario(name: &str) -> Option<FmTownsSmokeScenario> {
    match name.trim() {
        "fmtowns-smoke-33-crtc-sprites-rf5c68-120f" => {
            Some(FmTownsSmokeScenario::Default33CrtcSprites)
        }
        "fmtowns-smoke-16-dual-layer-15khz-120f" => {
            Some(FmTownsSmokeScenario::Profile16DualLayer15Khz)
        }
        "fmtowns-smoke-20-hicolor-640x480-jis-120f" => {
            Some(FmTownsSmokeScenario::Profile20HiColor640x480Jis)
        }
        "fmtowns-smoke-33-rf5c68-ym2612-cdda-180f" => {
            Some(FmTownsSmokeScenario::Audio33Rf5c68Ym2612Cdda)
        }
        "fmtowns-smoke-cow-scsi-fdd-cmos-120f" => Some(FmTownsSmokeScenario::StorageCowScsiFddCmos),
        _ => None,
    }
}

/// Computes the deterministic sparse `.wcov` CoW sidecar path adjacent to an HDD image
/// (e.g. `disk.hdi` -> `disk.hdi.wcov` or `drivec.vhd` -> `drivec.vhd.wcov`).
pub fn cow_sidecar_path(hdd_path: &Path) -> PathBuf {
    let mut os = hdd_path.as_os_str().to_os_string();
    os.push(".wcov");
    PathBuf::from(os)
}

/// Flushes modified DOS FDD_A/FDD_B floppy images and dirty HDD_C sparse Copy-on-Write (`WCOV`)
/// overlay blocks when `config.writable_file_backing` is enabled.
///
/// Must be called **before** `machine.flush_persistent_storage()`.
pub fn flush_dos_persistent_media(
    machine: &mut dyn CliMachine,
    config: &MachineLaunchConfig,
) -> Result<(), CliError> {
    if config.system != SystemId::Dos || !config.writable_file_backing {
        return Ok(());
    }
    #[cfg(feature = "sys-dos")]
    {
        let Some(dos) = downcast_dos_mut(machine) else {
            return Ok(());
        };
        let mut bindings: Vec<(u8, &Path)> = Vec::new();
        if let Some(primary) = config.media_path.as_deref() {
            let slot = resolve_primary_media_slot(SystemId::Dos, primary);
            bindings.push((slot, primary));
        }
        for (slot, path) in &config.extra_media_slots {
            bindings.push((*slot, path.as_path()));
        }
        let mut flushed_hdd_cow = false;
        for (slot_id, path) in bindings {
            match slot_id {
                dos_media_slots::FDD_A | dos_media_slots::FDD_B
                    if dos.media_slot_dirty(slot_id) =>
                {
                    match fs::OpenOptions::new().write(true).open(path) {
                        Ok(_) => {
                            let bytes = dos.export_media_bytes(slot_id);
                            if !bytes.is_empty() {
                                fs::write(path, &bytes)?;
                            }
                        }
                        Err(err) if err.kind() == std::io::ErrorKind::PermissionDenied => {}
                        Err(err) => return Err(CliError::Io(err)),
                    }
                }
                dos_media_slots::HDD_C if dos.media_slot_dirty(dos_media_slots::HDD_C) => {
                    let overlay = dos.export_cow_overlay(dos_media_slots::HDD_C);
                    if !overlay.is_empty() {
                        let target = config
                            .dos_save_path
                            .clone()
                            .unwrap_or_else(|| cow_sidecar_path(path));
                        if let Some(parent) = target.parent() {
                            if !parent.as_os_str().is_empty() {
                                let _ = fs::create_dir_all(parent);
                            }
                        }
                        match fs::write(&target, &overlay) {
                            Ok(()) => flushed_hdd_cow = true,
                            Err(err) if err.kind() == std::io::ErrorKind::PermissionDenied => {}
                            Err(err) => return Err(CliError::Io(err)),
                        }
                    }
                }
                _ => {}
            }
        }
        if !flushed_hdd_cow {
            if let Some(save_path) = &config.dos_save_path {
                if dos.media_slot_dirty(dos_media_slots::HDD_C) {
                    let overlay = dos.export_cow_overlay(dos_media_slots::HDD_C);
                    if !overlay.is_empty() {
                        if let Some(parent) = save_path.parent() {
                            if !parent.as_os_str().is_empty() {
                                let _ = fs::create_dir_all(parent);
                            }
                        }
                        fs::write(save_path, &overlay)?;
                    }
                }
            }
        }
    }
    #[cfg(not(feature = "sys-dos"))]
    let _ = machine;
    Ok(())
}

/// Flushes modified FM Towns FDD0/FDD1 floppy images, dirty SCSI HDD0 sparse Copy-on-Write
/// (`WCOV`) overlay blocks, and dirty 8 KiB CMOS RAM when `config.writable_file_backing` is enabled.
///
/// Must be called **before** `machine.flush_persistent_storage()`.
pub fn flush_fmtowns_persistent_media(
    machine: &mut dyn CliMachine,
    config: &MachineLaunchConfig,
) -> Result<(), CliError> {
    if config.system != SystemId::FmTowns || !config.writable_file_backing {
        return Ok(());
    }
    #[cfg(feature = "sys-fmtowns")]
    {
        let Some(ft) = downcast_fmtowns_mut(machine) else {
            return Ok(());
        };
        let mut bindings: Vec<(u8, &Path)> = Vec::new();
        if let Some(primary) = config.media_path.as_deref() {
            let slot = resolve_primary_media_slot(SystemId::FmTowns, primary);
            bindings.push((slot, primary));
        }
        for (slot, path) in &config.extra_media_slots {
            bindings.push((*slot, path.as_path()));
        }
        let mut flushed_hdd_cow = false;
        let mut flushed_cmos = false;
        for (slot_id, path) in bindings {
            match slot_id {
                fmtowns_media_slots::FDD0 | fmtowns_media_slots::FDD1
                    if ft.media_slot_dirty(slot_id) =>
                {
                    match fs::OpenOptions::new().write(true).open(path) {
                        Ok(_) => {
                            let bytes = ft.export_media_bytes(slot_id);
                            if !bytes.is_empty() {
                                fs::write(path, &bytes)?;
                            }
                        }
                        Err(err) if err.kind() == std::io::ErrorKind::PermissionDenied => {}
                        Err(err) => return Err(CliError::Io(err)),
                    }
                }
                fmtowns_media_slots::HDD0 if ft.media_slot_dirty(fmtowns_media_slots::HDD0) => {
                    let overlay = ft.export_cow_overlay(fmtowns_media_slots::HDD0);
                    if !overlay.is_empty() {
                        let save_is_wcov = config.fmtowns_save_path.as_ref().is_some_and(|p| {
                            p.extension()
                                .and_then(|e| e.to_str())
                                .is_some_and(|e| e.eq_ignore_ascii_case("wcov"))
                        });
                        let target = if save_is_wcov {
                            config.fmtowns_save_path.clone().unwrap()
                        } else {
                            cow_sidecar_path(path)
                        };
                        if let Some(parent) = target.parent() {
                            if !parent.as_os_str().is_empty() {
                                let _ = fs::create_dir_all(parent);
                            }
                        }
                        match fs::write(&target, &overlay) {
                            Ok(()) => flushed_hdd_cow = true,
                            Err(err) if err.kind() == std::io::ErrorKind::PermissionDenied => {}
                            Err(err) => return Err(CliError::Io(err)),
                        }
                    }
                }
                fmtowns_media_slots::CMOS if ft.media_slot_dirty(fmtowns_media_slots::CMOS) => {
                    let cmos = ft.export_media_bytes(fmtowns_media_slots::CMOS);
                    if !cmos.is_empty() {
                        if let Some(parent) = path.parent() {
                            if !parent.as_os_str().is_empty() {
                                let _ = fs::create_dir_all(parent);
                            }
                        }
                        fs::write(path, &cmos)?;
                        flushed_cmos = true;
                    }
                }
                _ => {}
            }
        }
        if let Some(save_path) = &config.fmtowns_save_path {
            let is_wcov = save_path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("wcov"));
            if is_wcov && !flushed_hdd_cow && ft.media_slot_dirty(fmtowns_media_slots::HDD0) {
                let overlay = ft.export_cow_overlay(fmtowns_media_slots::HDD0);
                if !overlay.is_empty() {
                    if let Some(parent) = save_path.parent() {
                        if !parent.as_os_str().is_empty() {
                            let _ = fs::create_dir_all(parent);
                        }
                    }
                    fs::write(save_path, &overlay)?;
                }
            } else if !is_wcov && !flushed_cmos && ft.media_slot_dirty(fmtowns_media_slots::CMOS) {
                let cmos = ft.export_media_bytes(fmtowns_media_slots::CMOS);
                if !cmos.is_empty() {
                    if let Some(parent) = save_path.parent() {
                        if !parent.as_os_str().is_empty() {
                            let _ = fs::create_dir_all(parent);
                        }
                    }
                    fs::write(save_path, &cmos)?;
                }
            }
        }
    }
    #[cfg(not(feature = "sys-fmtowns"))]
    let _ = machine;
    Ok(())
}

/// Flushes modified Commodore 64 writable media (`DISK8` `.d64`/`.g64` and `EASYFLASH` `.crt`)
/// when `config.writable_file_backing` is enabled.
///
/// Returns `true` when `path` is an existing non-empty CCS64 `.crt` image (`C64 CARTRIDGE   `).
fn is_existing_c64_crt_file(path: &Path) -> bool {
    use std::io::Read;
    let Ok(mut f) = fs::File::open(path) else {
        return false;
    };
    let Ok(meta) = f.metadata() else {
        return false;
    };
    if meta.len() < 64 {
        return false;
    }
    let mut magic = [0u8; 16];
    f.read_exact(&mut magic).is_ok() && &magic == b"C64 CARTRIDGE   "
}

/// Returns `true` when `path` uses a C64 floppy disk extension (`.d64` or `.g64`).
fn is_c64_disk_save_ext(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("d64") || e.eq_ignore_ascii_case("g64"))
}

/// Writes `bytes` to `target`, creating parent directories when needed (ignoring permission errors).
fn write_c64_save_bytes(target: &Path, bytes: &[u8]) -> Result<(), CliError> {
    if bytes.is_empty() {
        return Ok(());
    }
    if let Some(parent) = target.parent() {
        if !parent.as_os_str().is_empty() {
            let _ = fs::create_dir_all(parent);
        }
    }
    match fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(false)
        .open(target)
    {
        Ok(_) => {
            fs::write(target, bytes)?;
        }
        Err(err) if err.kind() == std::io::ErrorKind::PermissionDenied => {}
        Err(err) => return Err(CliError::Io(err)),
    }
    Ok(())
}

/// Flushes modified Commodore 64 `DISK8` (`.d64`/`.g64`) and `EASYFLASH` (`.crt`) images when
/// `config.writable_file_backing` is enabled, honoring `config.c64_save_path` overlay redirection
/// so primary EasyFlash `.crt` or base disk images are never clobbered when `--save` is active.
///
/// Must be called **before** `machine.flush_persistent_storage()`.
pub fn flush_c64_persistent_media(
    machine: &mut dyn CliMachine,
    config: &MachineLaunchConfig,
) -> Result<(), CliError> {
    if config.system != SystemId::C64 || !config.writable_file_backing {
        return Ok(());
    }
    #[cfg(feature = "sys-c64")]
    {
        let Some(c64) = machine.as_any_mut().downcast_mut::<C64Machine>() else {
            return Ok(());
        };
        let mut bindings: Vec<(u8, &Path)> = Vec::new();
        if let Some(primary) = config.media_path.as_deref() {
            let slot = resolve_primary_media_slot(SystemId::C64, primary);
            bindings.push((slot, primary));
        }
        for (slot, path) in &config.extra_media_slots {
            bindings.push((*slot, path.as_path()));
        }
        let has_easyflash_binding = bindings
            .iter()
            .any(|&(s, _)| s == c64_media_slots::EASYFLASH);
        let save_is_disk_ext = config
            .c64_save_path
            .as_deref()
            .is_some_and(is_c64_disk_save_ext);
        let mut flushed_save_overlay = false;
        for (slot_id, path) in bindings {
            if !c64.media_slot_dirty(slot_id) {
                continue;
            }
            match slot_id {
                c64_media_slots::EASYFLASH | c64_media_slots::CARTRIDGE => {
                    let target = config.c64_save_path.as_deref().unwrap_or(path);
                    let bytes = c64.export_media_bytes(slot_id);
                    write_c64_save_bytes(target, &bytes)?;
                    if config.c64_save_path.is_some() {
                        flushed_save_overlay = true;
                    }
                }
                c64_media_slots::DISK8 => {
                    let target = if save_is_disk_ext && !has_easyflash_binding {
                        config.c64_save_path.as_deref().unwrap_or(path)
                    } else {
                        path
                    };
                    let bytes = c64.export_media_bytes(slot_id);
                    write_c64_save_bytes(target, &bytes)?;
                    if save_is_disk_ext && !has_easyflash_binding && config.c64_save_path.is_some()
                    {
                        flushed_save_overlay = true;
                    }
                }
                _ => {}
            }
        }
        if !flushed_save_overlay {
            if let Some(save_path) = config.c64_save_path.as_deref() {
                if c64.media_slot_dirty(c64_media_slots::EASYFLASH) {
                    let bytes = c64.export_media_bytes(c64_media_slots::EASYFLASH);
                    write_c64_save_bytes(save_path, &bytes)?;
                }
            }
        }
    }
    #[cfg(not(feature = "sys-c64"))]
    let _ = machine;
    Ok(())
}

/// Flushes modified Commodore Amiga `DF0..DF3` `.adf` floppy images and dirty `HDF0` sparse
/// Copy-on-Write (`WCOV`) overlay blocks when `config.writable_file_backing` is enabled.
///
/// Must be called **before** `machine.flush_persistent_storage()`.
pub fn flush_amiga_persistent_media(
    machine: &mut dyn CliMachine,
    config: &MachineLaunchConfig,
) -> Result<(), CliError> {
    if config.system != SystemId::Amiga || !config.writable_file_backing {
        return Ok(());
    }
    #[cfg(feature = "sys-amiga")]
    {
        let Some(amiga) = machine.as_any_mut().downcast_mut::<AmigaMachine>() else {
            return Ok(());
        };
        let mut bindings: Vec<(u8, &Path)> = Vec::new();
        if let Some(primary) = config.media_path.as_deref() {
            let slot = resolve_primary_media_slot(SystemId::Amiga, primary);
            bindings.push((slot, primary));
        }
        for (slot, path) in &config.extra_media_slots {
            bindings.push((*slot, path.as_path()));
        }
        let mut flushed_hdf_cow = false;
        for (slot_id, path) in bindings {
            match slot_id {
                amiga_media_slots::DF0..=amiga_media_slots::DF3
                    if amiga.media_slot_dirty(slot_id) =>
                {
                    match fs::OpenOptions::new().write(true).open(path) {
                        Ok(_) => {
                            let bytes = amiga.export_media_bytes(slot_id);
                            if !bytes.is_empty() {
                                fs::write(path, &bytes)?;
                            }
                        }
                        Err(err) if err.kind() == std::io::ErrorKind::PermissionDenied => {}
                        Err(err) => return Err(CliError::Io(err)),
                    }
                }
                amiga_media_slots::HDF0 if amiga.media_slot_dirty(amiga_media_slots::HDF0) => {
                    let overlay = amiga.export_cow_overlay(amiga_media_slots::HDF0);
                    if !overlay.is_empty() {
                        let target = config
                            .amiga_save_path
                            .clone()
                            .unwrap_or_else(|| cow_sidecar_path(path));
                        if let Some(parent) = target.parent() {
                            if !parent.as_os_str().is_empty() {
                                let _ = fs::create_dir_all(parent);
                            }
                        }
                        match fs::write(&target, &overlay) {
                            Ok(()) => flushed_hdf_cow = true,
                            Err(err) if err.kind() == std::io::ErrorKind::PermissionDenied => {}
                            Err(err) => return Err(CliError::Io(err)),
                        }
                    }
                }
                _ => {}
            }
        }
        if !flushed_hdf_cow {
            if let Some(save_path) = &config.amiga_save_path {
                if amiga.media_slot_dirty(amiga_media_slots::HDF0) {
                    let overlay = amiga.export_cow_overlay(amiga_media_slots::HDF0);
                    if !overlay.is_empty() {
                        if let Some(parent) = save_path.parent() {
                            if !parent.as_os_str().is_empty() {
                                let _ = fs::create_dir_all(parent);
                            }
                        }
                        fs::write(save_path, &overlay)?;
                    }
                }
            }
        }
    }
    #[cfg(not(feature = "sys-amiga"))]
    let _ = machine;
    Ok(())
}

/// Computes the deterministic sparse `.wcov` CoW sidecar path adjacent to a PC-98 HDD image
/// (e.g. `disk.hdi` -> `disk.hdi.wcov`).
pub fn pc98_cow_sidecar_path(hdd_path: &Path) -> PathBuf {
    let mut os = hdd_path.as_os_str().to_os_string();
    os.push(".wcov");
    PathBuf::from(os)
}

/// Flushes modified PC-98 FDD0/FDD1 disk images back to their source files and persists dirty
/// HDD0 sparse Copy-on-Write (`WCOV`) blocks into an adjacent `.wcov` sidecar file when
/// `config.writable_file_backing` is enabled.
///
/// Must be called **before** `machine.flush_persistent_storage()` because `Pc98Storage::flush_all`
/// clears the in-memory FDC/CoW dirty flags.
pub fn flush_pc98_persistent_media(
    machine: &mut dyn CliMachine,
    config: &MachineLaunchConfig,
) -> Result<(), CliError> {
    if config.system != SystemId::Pc98 || !config.writable_file_backing {
        return Ok(());
    }
    #[cfg(feature = "sys-pc98")]
    {
        let Some(pc98) = machine.as_any_mut().downcast_mut::<Pc98Machine>() else {
            return Ok(());
        };
        let mut bindings: Vec<(u8, &Path)> = Vec::new();
        if let Some(primary) = config.media_path.as_deref() {
            let slot = resolve_primary_media_slot(SystemId::Pc98, primary);
            bindings.push((slot, primary));
        }
        for (slot, path) in &config.extra_media_slots {
            bindings.push((*slot, path.as_path()));
        }
        for (slot_id, path) in bindings {
            match slot_id {
                pc98_media_slots::FDD0 | pc98_media_slots::FDD1
                    if pc98.media_slot_dirty(slot_id) =>
                {
                    match fs::OpenOptions::new().write(true).open(path) {
                        Ok(_) => {
                            let bytes = pc98.export_media_bytes(slot_id);
                            if !bytes.is_empty() {
                                fs::write(path, &bytes)?;
                            }
                        }
                        Err(err) if err.kind() == std::io::ErrorKind::PermissionDenied => {}
                        Err(err) => return Err(CliError::Io(err)),
                    }
                }
                pc98_media_slots::HDD0 if pc98.media_slot_dirty(pc98_media_slots::HDD0) => {
                    let overlay = pc98.export_cow_overlay(pc98_media_slots::HDD0);
                    if !overlay.is_empty() {
                        let sidecar = pc98_cow_sidecar_path(path);
                        if let Some(parent) = sidecar.parent() {
                            if !parent.as_os_str().is_empty() {
                                let _ = fs::create_dir_all(parent);
                            }
                        }
                        match fs::write(&sidecar, &overlay) {
                            Ok(()) => {}
                            Err(err) if err.kind() == std::io::ErrorKind::PermissionDenied => {}
                            Err(err) => return Err(CliError::Io(err)),
                        }
                    }
                }
                _ => {}
            }
        }
    }
    #[cfg(not(feature = "sys-pc98"))]
    let _ = machine;
    Ok(())
}

/// Opens a read-only streaming [`BlockStorage`] for optical discs / executables:
/// always streams via [`FileBlockStorage`] (wrapping in a 64 KiB `LruBlockCache` when
/// `> 64 MiB`) so 700 MiB+ CD-ROM images mount instantaneously with zero full-file RAM copy.
#[cfg(any(
    feature = "sys-psx",
    feature = "sys-pce",
    feature = "sys-dc",
    feature = "sys-saturn",
    feature = "sys-dos",
    feature = "sys-fmtowns",
    feature = "sys-mcd"
))]
fn open_optical_stream_storage(path: &Path) -> Result<Box<dyn BlockStorage>, CliError> {
    let fbs = FileBlockStorage::open_read_only(path)?;
    if fbs.len() > SMALL_MEDIA_RAM_THRESHOLD {
        Ok(Box::new(LruBlockCache::new(
            fbs,
            DEFAULT_WASM_CACHE_BLOCKS * 4,
        )))
    } else {
        Ok(Box::new(fbs))
    }
}

/// Resolves a `.cue`/`.gdi` track filename against `base_dir` with case-insensitive fallback
/// so sheets referencing e.g. `Seektest2.iso` vs `seektest2.iso` work on Linux & macOS.
#[cfg(any(
    feature = "sys-psx",
    feature = "sys-pce",
    feature = "sys-dc",
    feature = "sys-saturn",
    feature = "sys-dos",
    feature = "sys-fmtowns",
    feature = "sys-mcd"
))]
fn resolve_cue_track_path(base_dir: &Path, filename: &str) -> PathBuf {
    let exact = base_dir.join(filename);
    if exact.is_file() {
        return exact;
    }
    let leaf = Path::new(filename)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(filename);
    if let Ok(entries) = fs::read_dir(base_dir) {
        for entry in entries.flatten() {
            if let Some(name) = entry.file_name().to_str() {
                if name.eq_ignore_ascii_case(leaf) {
                    return entry.path();
                }
            }
        }
    }
    exact
}

/// Mounts a PCE CD-ROM² disc path (`.cue`, `.chd`, `.iso`, `.bin`) via streaming [`FileBlockStorage`].
#[cfg(feature = "sys-pce")]
fn mount_pce_disc_path(machine: &mut dyn CliMachine, path: &Path) -> Result<(), CliError> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if ext == "cue" {
        let cue_text = fs::read_to_string(path)?;
        let sheet = parse_cue(&cue_text).map_err(|e| {
            CliError::InvalidArgument(format!("invalid .cue sheet '{}': {e}", path.display()))
        })?;
        let base_dir = path.parent().unwrap_or_else(|| Path::new("."));
        let files = wasmulator_native_engine::open_cue_track_files(&sheet, |filename| {
            let file_path = resolve_cue_track_path(base_dir, filename);
            open_optical_stream_storage(&file_path)
        })
        .map_err(|e| {
            CliError::InvalidArgument(format!("failed to open .cue '{}': {e}", path.display()))
        })?;
        let pce = machine
            .as_any_mut()
            .downcast_mut::<PceMachine>()
            .ok_or_else(|| {
                CliError::InvalidArgument(String::from(
                    ".cue mounting requires a PceMachine instance",
                ))
            })?;
        pce.mount_cue_disc(&cue_text, files)?;
        return Ok(());
    }
    let storage = open_optical_stream_storage(path)?;
    machine.mount_media(pce_media_slots::CDROM_DISC, storage)?;
    Ok(())
}

/// Opens a single PSX disc entry (`.cue`, `.chd`, `.iso`, `.bin`) as a boxed [`OpenedDisc`].
#[cfg(feature = "sys-psx")]
fn open_psx_optical_entry(
    path: &Path,
) -> Result<Box<dyn wasmulator_cdrom_drive::CdImage>, CliError> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if ext == "cue" {
        let cue_text = fs::read_to_string(path)?;
        let sheet = parse_cue(&cue_text).map_err(|e| {
            CliError::InvalidArgument(format!("invalid .cue sheet '{}': {e}", path.display()))
        })?;
        let base_dir = path.parent().unwrap_or_else(|| Path::new("."));
        let files = wasmulator_native_engine::open_cue_track_files(&sheet, |filename| {
            let file_path = resolve_cue_track_path(base_dir, filename);
            open_optical_stream_storage(&file_path)
        })
        .map_err(|e| {
            CliError::InvalidArgument(format!("failed to open .cue '{}': {e}", path.display()))
        })?;
        let opened = OpenedDisc::open_cue(&cue_text, files).map_err(|e| {
            CliError::InvalidArgument(format!("failed to open .cue '{}': {e}", path.display()))
        })?;
        Ok(Box::new(opened))
    } else {
        let storage = open_optical_stream_storage(path)?;
        let opened = OpenedDisc::open_auto(storage).map_err(|e| {
            CliError::InvalidArgument(format!("failed to open disc '{}': {e}", path.display()))
        })?;
        Ok(Box::new(opened))
    }
}

/// Mounts a PSX disc or executable path (`.cue`, `.m3u`, `.chd`, `.iso`, `.bin`, `.psexe`, `.psx`)
/// onto `machine` via streaming [`FileBlockStorage`] without reading large discs into RAM.
#[cfg(feature = "sys-psx")]
fn mount_psx_disc_path(machine: &mut dyn CliMachine, path: &Path) -> Result<(), CliError> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if ext == "cue" {
        let cue_text = fs::read_to_string(path)?;
        let sheet = parse_cue(&cue_text).map_err(|e| {
            CliError::InvalidArgument(format!("invalid .cue sheet '{}': {e}", path.display()))
        })?;
        let base_dir = path.parent().unwrap_or_else(|| Path::new("."));
        let files = wasmulator_native_engine::open_cue_track_files(&sheet, |filename| {
            let file_path = resolve_cue_track_path(base_dir, filename);
            open_optical_stream_storage(&file_path)
        })
        .map_err(|e| {
            CliError::InvalidArgument(format!("failed to open .cue '{}': {e}", path.display()))
        })?;
        let psx = machine
            .as_any_mut()
            .downcast_mut::<PsxMachine>()
            .ok_or_else(|| {
                CliError::InvalidArgument(String::from(
                    ".cue mounting requires a PsxMachine instance",
                ))
            })?;
        psx.mount_cue_disc(&cue_text, files)?;
        return Ok(());
    }
    if ext == "m3u" {
        let m3u_text = fs::read_to_string(path)?;
        let playlist = parse_m3u(&m3u_text);
        let base_dir = path.parent().unwrap_or_else(|| Path::new("."));
        let mut entries = playlist.entries.iter();
        let first_rel = entries.next().ok_or_else(|| {
            CliError::InvalidArgument(format!("empty .m3u playlist '{}'", path.display()))
        })?;
        let first_path = base_dir.join(first_rel);
        mount_psx_disc_path(machine, &first_path)?;
        if let Some(psx) = machine.as_any_mut().downcast_mut::<PsxMachine>() {
            for rel in entries {
                let extra_path = base_dir.join(rel);
                let disc = open_psx_optical_entry(&extra_path)?;
                psx.bus_mut().cdrom.tray.add_disc(disc);
            }
        }
        return Ok(());
    }
    let storage = open_optical_stream_storage(path)?;
    machine.mount_media(psx_media_slots::DISC, storage)?;
    Ok(())
}

/// Mounts a Dreamcast GD-ROM disc or SH-4 executable path (`.gdi`, `.chd`, `.cdi`, `.iso`,
/// `.elf`, `.bin`) onto `machine` via streaming [`FileBlockStorage`].
#[cfg(feature = "sys-dc")]
fn mount_dc_disc_path(machine: &mut dyn CliMachine, path: &Path) -> Result<(), CliError> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if ext == "gdi" {
        let gdi_text = fs::read_to_string(path)?;
        let sheet = parse_gdi(&gdi_text).map_err(|e| {
            CliError::InvalidArgument(format!("invalid .gdi sheet '{}': {e}", path.display()))
        })?;
        let base_dir = path.parent().unwrap_or_else(|| Path::new("."));
        let mut files: Vec<Box<dyn BlockStorage>> = Vec::with_capacity(sheet.tracks.len());
        for track in &sheet.tracks {
            let file_path = resolve_cue_track_path(base_dir, &track.filename);
            files.push(open_optical_stream_storage(&file_path)?);
        }
        let dc = machine
            .as_any_mut()
            .downcast_mut::<DcMachine>()
            .ok_or_else(|| {
                CliError::InvalidArgument(String::from(
                    ".gdi mounting requires a DcMachine instance",
                ))
            })?;
        dc.mount_gdi(&gdi_text, files)?;
        return Ok(());
    }
    let storage = open_optical_stream_storage(path)?;
    machine.mount_media(dc_media_slots::DISC, storage)?;
    Ok(())
}

/// Opens a single Saturn CD-ROM disc entry (`.cue`, `.chd`, `.iso`, `.bin`) as a boxed [`CdImage`].
#[cfg(feature = "sys-saturn")]
fn open_saturn_optical_entry(
    path: &Path,
) -> Result<Box<dyn wasmulator_cdrom_drive::CdImage>, CliError> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if ext == "cue" {
        let cue_text = fs::read_to_string(path)?;
        let sheet = parse_cue(&cue_text).map_err(|e| {
            CliError::InvalidArgument(format!(
                "invalid Saturn .cue sheet '{}': {e}",
                path.display()
            ))
        })?;
        let base_dir = path.parent().unwrap_or_else(|| Path::new("."));
        let files = wasmulator_native_engine::open_cue_track_files(&sheet, |filename| {
            let file_path = resolve_cue_track_path(base_dir, filename);
            open_optical_stream_storage(&file_path)
        })
        .map_err(|e| {
            CliError::InvalidArgument(format!(
                "failed to open Saturn .cue '{}': {e}",
                path.display()
            ))
        })?;
        let opened = OpenedDisc::open_cue(&cue_text, files).map_err(|e| {
            CliError::InvalidArgument(format!(
                "failed to open Saturn .cue '{}': {e}",
                path.display()
            ))
        })?;
        Ok(Box::new(opened))
    } else {
        let storage = open_optical_stream_storage(path)?;
        let opened = OpenedDisc::open_auto(storage).map_err(|e| {
            CliError::InvalidArgument(format!(
                "failed to open Saturn disc '{}': {e}",
                path.display()
            ))
        })?;
        Ok(Box::new(opened))
    }
}

/// Mounts a Sega Saturn CD-ROM disc or SH-2 executable path (`.cue`, `.m3u`, `.chd`, `.iso`,
/// `.bin`, `.elf`) onto `machine` via streaming [`FileBlockStorage`].
#[cfg(feature = "sys-saturn")]
fn mount_saturn_disc_path(machine: &mut dyn CliMachine, path: &Path) -> Result<(), CliError> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if ext == "cue" {
        let cue_text = fs::read_to_string(path)?;
        let sheet = parse_cue(&cue_text).map_err(|e| {
            CliError::InvalidArgument(format!(
                "invalid Saturn .cue sheet '{}': {e}",
                path.display()
            ))
        })?;
        let base_dir = path.parent().unwrap_or_else(|| Path::new("."));
        let files = wasmulator_native_engine::open_cue_track_files(&sheet, |filename| {
            let file_path = resolve_cue_track_path(base_dir, filename);
            open_optical_stream_storage(&file_path)
        })
        .map_err(|e| {
            CliError::InvalidArgument(format!(
                "failed to open Saturn .cue '{}': {e}",
                path.display()
            ))
        })?;
        let saturn = machine
            .as_any_mut()
            .downcast_mut::<SaturnMachine>()
            .ok_or_else(|| {
                CliError::InvalidArgument(String::from(
                    ".cue mounting requires a SaturnMachine instance",
                ))
            })?;
        saturn.mount_cue(&cue_text, files)?;
        return Ok(());
    }
    if ext == "m3u" {
        let m3u_text = fs::read_to_string(path)?;
        let playlist = parse_m3u(&m3u_text);
        let base_dir = path.parent().unwrap_or_else(|| Path::new("."));
        let mut entries = playlist.entries.iter();
        let first_rel = entries.next().ok_or_else(|| {
            CliError::InvalidArgument(format!("empty .m3u playlist '{}'", path.display()))
        })?;
        let first_path = base_dir.join(first_rel);
        mount_saturn_disc_path(machine, &first_path)?;
        if let Some(saturn) = machine.as_any_mut().downcast_mut::<SaturnMachine>() {
            for rel in entries {
                let extra_path = base_dir.join(rel);
                let disc = open_saturn_optical_entry(&extra_path)?;
                saturn.bus_mut().cdblock.tray.add_disc(disc);
            }
        }
        return Ok(());
    }
    let storage = open_optical_stream_storage(path)?;
    machine.mount_media(saturn_media_slots::DISC, storage)?;
    Ok(())
}

/// Mounts a DOS IDE CD-ROM image (`.cue`, `.chd`, `.iso`, `.bin`) via 0-copy streaming.
#[cfg(feature = "sys-dos")]
fn mount_dos_cdrom_path(machine: &mut dyn CliMachine, path: &Path) -> Result<(), CliError> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if ext == "cue" {
        let cue_text = fs::read_to_string(path)?;
        let sheet = parse_cue(&cue_text).map_err(|e| {
            CliError::InvalidArgument(format!("invalid DOS .cue sheet '{}': {e}", path.display()))
        })?;
        let base_dir = path.parent().unwrap_or_else(|| Path::new("."));
        let files = wasmulator_native_engine::open_cue_track_files(&sheet, |filename| {
            let file_path = resolve_cue_track_path(base_dir, filename);
            open_optical_stream_storage(&file_path)
        })
        .map_err(|e| {
            CliError::InvalidArgument(format!("failed to open DOS .cue '{}': {e}", path.display()))
        })?;
        let dos = downcast_dos_mut(machine).ok_or_else(|| {
            CliError::InvalidArgument(String::from(".cue mounting requires a DosMachine instance"))
        })?;
        let disc = OpenedDisc::open_cue(&cue_text, files).map_err(|e| {
            CliError::InvalidArgument(format!("failed to open DOS .cue '{}': {e}", path.display()))
        })?;
        dos.bus_mut().storage.cdrom = wasmulator_cdrom_drive::DiscTray::with_disc(Box::new(disc));
        dos.bus_mut().storage.atapi.reset();
        return Ok(());
    }
    let storage = open_optical_stream_storage(path)?;
    machine.mount_media(dos_media_slots::CDROM, storage)?;
    Ok(())
}

/// Mounts an FM Towns CDC CD-ROM image (`.cue`, `.chd`, `.iso`, `.bin`) via 0-copy streaming.
#[cfg(feature = "sys-fmtowns")]
fn mount_fmtowns_cdrom_path(machine: &mut dyn CliMachine, path: &Path) -> Result<(), CliError> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if ext == "cue" {
        let cue_text = fs::read_to_string(path)?;
        let sheet = parse_cue(&cue_text).map_err(|e| {
            CliError::InvalidArgument(format!(
                "invalid FM Towns .cue sheet '{}': {e}",
                path.display()
            ))
        })?;
        let base_dir = path.parent().unwrap_or_else(|| Path::new("."));
        let files = wasmulator_native_engine::open_cue_track_files(&sheet, |filename| {
            let file_path = resolve_cue_track_path(base_dir, filename);
            open_optical_stream_storage(&file_path)
        })
        .map_err(|e| {
            CliError::InvalidArgument(format!(
                "failed to open FM Towns .cue '{}': {e}",
                path.display()
            ))
        })?;
        let ft = downcast_fmtowns_mut(machine).ok_or_else(|| {
            CliError::InvalidArgument(String::from(
                ".cue mounting requires an FmTownsMachine instance",
            ))
        })?;
        let disc = OpenedDisc::open_cue(&cue_text, files).map_err(|e| {
            CliError::InvalidArgument(format!(
                "failed to open FM Towns .cue '{}': {e}",
                path.display()
            ))
        })?;
        ft.bus_mut().storage.cdc.tray = wasmulator_cdrom_drive::DiscTray::with_disc(Box::new(disc));
        ft.bus_mut().storage.cdc.cdda_playing = false;
        ft.bus_mut().storage.cdc.cdda_sector_valid = false;
        return Ok(());
    }
    let storage = open_optical_stream_storage(path)?;
    machine.mount_media(fmtowns_media_slots::CDROM, storage)?;
    Ok(())
}

/// Opens a single Sega Mega-CD disc entry (`.cue`, `.chd`, `.iso`, `.bin`) as a boxed [`CdImage`].
#[cfg(feature = "sys-mcd")]
fn open_mcd_optical_entry(
    path: &Path,
) -> Result<Box<dyn wasmulator_cdrom_drive::CdImage>, CliError> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if ext == "cue" {
        let cue_text = fs::read_to_string(path)?;
        let sheet = parse_cue(&cue_text).map_err(|e| {
            CliError::InvalidArgument(format!(
                "invalid Mega-CD .cue sheet '{}': {e}",
                path.display()
            ))
        })?;
        let base_dir = path.parent().unwrap_or_else(|| Path::new("."));
        let files = wasmulator_native_engine::open_cue_track_files(&sheet, |filename| {
            let file_path = resolve_cue_track_path(base_dir, filename);
            open_optical_stream_storage(&file_path)
        })
        .map_err(|e| {
            CliError::InvalidArgument(format!(
                "failed to open Mega-CD .cue '{}': {e}",
                path.display()
            ))
        })?;
        let opened = OpenedDisc::open_cue(&cue_text, files).map_err(|e| {
            CliError::InvalidArgument(format!(
                "failed to open Mega-CD .cue '{}': {e}",
                path.display()
            ))
        })?;
        Ok(Box::new(opened))
    } else {
        let storage = open_optical_stream_storage(path)?;
        let opened = OpenedDisc::open_auto(storage).map_err(|e| {
            CliError::InvalidArgument(format!(
                "failed to open Mega-CD disc '{}': {e}",
                path.display()
            ))
        })?;
        Ok(Box::new(opened))
    }
}

/// Mounts a Sega Mega-CD disc or multi-disc playlist (`.cue`, `.m3u`, `.chd`, `.iso`, `.bin`).
#[cfg(feature = "sys-mcd")]
fn mount_mcd_disc_path(machine: &mut dyn CliMachine, path: &Path) -> Result<(), CliError> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if ext == "cue" {
        let cue_text = fs::read_to_string(path)?;
        let sheet = parse_cue(&cue_text).map_err(|e| {
            CliError::InvalidArgument(format!(
                "invalid Mega-CD .cue sheet '{}': {e}",
                path.display()
            ))
        })?;
        let base_dir = path.parent().unwrap_or_else(|| Path::new("."));
        let files = wasmulator_native_engine::open_cue_track_files(&sheet, |filename| {
            let file_path = resolve_cue_track_path(base_dir, filename);
            open_optical_stream_storage(&file_path)
        })
        .map_err(|e| {
            CliError::InvalidArgument(format!(
                "failed to open Mega-CD .cue '{}': {e}",
                path.display()
            ))
        })?;
        let mcd = machine
            .as_any_mut()
            .downcast_mut::<McdMachine>()
            .ok_or_else(|| {
                CliError::InvalidArgument(String::from(
                    ".cue mounting requires an McdMachine instance",
                ))
            })?;
        mcd.mount_cue_files(&cue_text, files)?;
        return Ok(());
    }
    if ext == "m3u" {
        let m3u_text = fs::read_to_string(path)?;
        let playlist = parse_m3u(&m3u_text);
        let base_dir = path.parent().unwrap_or_else(|| Path::new("."));
        if playlist.entries.is_empty() {
            return Err(CliError::InvalidArgument(format!(
                "empty .m3u playlist '{}'",
                path.display()
            )));
        }
        let mut discs = Vec::with_capacity(playlist.entries.len());
        for rel in &playlist.entries {
            discs.push(open_mcd_optical_entry(&base_dir.join(rel))?);
        }
        let mcd = machine
            .as_any_mut()
            .downcast_mut::<McdMachine>()
            .ok_or_else(|| {
                CliError::InvalidArgument(String::from(
                    ".m3u mounting requires an McdMachine instance",
                ))
            })?;
        mcd.mount_multi_disc(discs)?;
        return Ok(());
    }
    let storage = open_optical_stream_storage(path)?;
    machine.mount_media(mcd_media_slots::DISC, storage)?;
    Ok(())
}

/// Mounts firmware slots and primary/secondary media slots onto a newly created [`CliMachine`].
pub fn mount_launch_assets(
    machine: &mut dyn CliMachine,
    config: &MachineLaunchConfig,
) -> Result<(), CliError> {
    #[cfg(feature = "sys-msx")]
    let msx_mapper_override = match config.mapper.as_deref() {
        Some(raw) => {
            if config.system != SystemId::Msx {
                return Err(CliError::InvalidArgument(format!(
                    "--mapper '{raw}' is only supported for '--system msx'"
                )));
            }
            Some(parse_msx_mapper(raw)?)
        }
        None => None,
    };
    #[cfg(not(feature = "sys-msx"))]
    if let Some(raw) = config.mapper.as_deref() {
        if config.system != SystemId::Msx {
            return Err(CliError::InvalidArgument(format!(
                "--mapper '{raw}' is only supported for '--system msx'"
            )));
        }
        return Err(disabled_system_error(SystemId::Msx, "sys-msx"));
    }

    // 1. Mount all firmware / BIOS slots first so system slots and expansions are ready.
    for (raw_slot_id, path) in &config.bios_slots {
        let slot_id = normalize_firmware_slot_id(config.system, raw_slot_id, path);
        let data = fs::read(path)?;
        machine.mount_firmware(&slot_id, data)?;
    }

    // 2. Collect primary + secondary media slot bindings and reject duplicate slot assignments.
    let mut media_bindings: Vec<(u8, &Path)> = Vec::new();
    if let Some(primary_path) = &config.media_path {
        let slot_id = resolve_primary_media_slot(config.system, primary_path);
        media_bindings.push((slot_id, primary_path.as_path()));
    }
    for (slot_id, path) in &config.extra_media_slots {
        if media_bindings.iter().any(|&(s, _)| s == *slot_id) {
            return Err(CliError::InvalidArgument(format!(
                "media slot {slot_id} specified multiple times (conflict with '{}')",
                path.display()
            )));
        }
        media_bindings.push((*slot_id, path.as_path()));
    }
    // Mount lower slot IDs first so Cartridge (slot 0) initializes before Battery SRAM (slot 1).
    media_bindings.sort_by_key(|&(slot_id, _)| slot_id);

    // 2b. When Mega Drive or SMS/GG is launched without an explicit Cartridge in slot 0
    //     (e.g. `bench`, `test-suite`, or smoke `run`/`debug`/`tui`), mount the clean-room
    //     synthetic smoke ROM first so any secondary slot 1 save media attaches cleanly.
    #[cfg(feature = "sys-md")]
    if config.system == SystemId::Md
        && !media_bindings
            .iter()
            .any(|&(s, _)| s == md_media_slots::CARTRIDGE)
    {
        machine.mount_media(
            md_media_slots::CARTRIDGE,
            Box::new(MemoryBlockStorage::new_read_only(
                wasmulator_md::build_synthetic_smoke_rom(),
            )),
        )?;
    }
    #[cfg(feature = "sys-sms")]
    if config.system == SystemId::Sms
        && !media_bindings
            .iter()
            .any(|&(s, _)| s == sms_media_slots::CARTRIDGE)
    {
        let is_gg = config
            .profile
            .as_deref()
            .is_some_and(|p| p.eq_ignore_ascii_case("game-gear") || p.eq_ignore_ascii_case("gg"));
        let smoke_rom = if is_gg {
            wasmulator_sms::build_synthetic_gg_smoke_rom()
        } else {
            wasmulator_sms::build_synthetic_sms_smoke_rom()
        };
        machine.mount_media(
            sms_media_slots::CARTRIDGE,
            Box::new(MemoryBlockStorage::new_read_only(smoke_rom)),
        )?;
    }

    // 3. Mount each media slot with read-only or writable backing per SystemDescriptor,
    //    applying MSX `--mapper` override to Cartridge Slot A when specified.
    let desc = machine.descriptor();
    for &(slot_id, path) in &media_bindings {
        #[cfg(feature = "sys-msx")]
        if config.system == SystemId::Msx && slot_id == msx_media_slots::CART_A {
            if let Some(mapper) = msx_mapper_override {
                let bytes = fs::read(path)?;
                let msx = machine
                    .as_any_mut()
                    .downcast_mut::<MsxMachine>()
                    .ok_or_else(|| {
                        CliError::InvalidArgument(String::from(
                            "--mapper override requires an MsxMachine instance",
                        ))
                    })?;
                msx.load_rom_bytes(msx_media_slots::CART_A, bytes, Some(mapper))?;
                continue;
            }
        }
        if config.system == SystemId::Snes && slot_id == snes_media_slots::BATTERY_SRAM {
            let storage = open_growable_save_storage(path, config.writable_file_backing)?;
            machine.mount_media(slot_id, storage)?;
            continue;
        }
        if config.system == SystemId::Nds && slot_id == nds_media_slots::GAME_CARD {
            // Stream Game Card ROM synchronously via `FileBlockStorage` directly into `sys-nds`'s
            // built-in 64 KiB `LruBlockCache` so >64 MiB / 512 MiB ROMs never copy into RAM.
            let storage = FileBlockStorage::open_read_only(path)?;
            machine.mount_media(slot_id, Box::new(storage))?;
            continue;
        }
        if config.system == SystemId::Nds && slot_id == nds_media_slots::SAVE_BACKUP {
            let storage = open_growable_save_storage(path, config.writable_file_backing)?;
            machine.mount_media(slot_id, storage)?;
            continue;
        }
        if config.system == SystemId::Psp && slot_id == psp_media_slots::UMD_DISC {
            // Stream UMD ISO/CSO & executable media synchronously via `FileBlockStorage`
            // directly into `sys-psp`'s built-in 64 KiB `LruBlockCache` + `CsoBlockStorage`
            // so 1.5+ GiB discs boot instantaneously with zero full-file RAM read!
            let storage = FileBlockStorage::open_read_only(path)?;
            machine.mount_media(slot_id, Box::new(storage))?;
            continue;
        }
        if config.system == SystemId::Psp && slot_id == psp_media_slots::MEMORY_STICK {
            let storage = open_growable_save_storage(path, config.writable_file_backing)?;
            machine.mount_media(slot_id, storage)?;
            continue;
        }
        if config.system == SystemId::Gba && slot_id == gba_media_slots::SAVE {
            let storage = open_growable_save_storage(path, config.writable_file_backing)?;
            machine.mount_media(slot_id, storage)?;
            continue;
        }
        if config.system == SystemId::Gb && slot_id == gb_media_slots::SAVE_RAM {
            let storage = open_growable_save_storage(path, config.writable_file_backing)?;
            machine.mount_media(slot_id, storage)?;
            continue;
        }
        if config.system == SystemId::Psx && slot_id == psx_media_slots::DISC {
            #[cfg(feature = "sys-psx")]
            {
                mount_psx_disc_path(machine, path)?;
                continue;
            }
            #[cfg(not(feature = "sys-psx"))]
            {
                return Err(disabled_system_error(SystemId::Psx, "sys-psx"));
            }
        }
        if config.system == SystemId::Psx
            && (slot_id == psx_media_slots::MC0 || slot_id == psx_media_slots::MC1)
        {
            let storage = open_growable_save_storage(path, config.writable_file_backing)?;
            machine.mount_media(slot_id, storage)?;
            continue;
        }
        if config.system == SystemId::Pce && slot_id == pce_media_slots::CDROM_DISC {
            #[cfg(feature = "sys-pce")]
            {
                mount_pce_disc_path(machine, path)?;
                continue;
            }
            #[cfg(not(feature = "sys-pce"))]
            {
                return Err(disabled_system_error(SystemId::Pce, "sys-pce"));
            }
        }
        if config.system == SystemId::Pce && slot_id == pce_media_slots::BRAM {
            let storage = open_growable_save_storage(path, config.writable_file_backing)?;
            machine.mount_media(slot_id, storage)?;
            continue;
        }
        if config.system == SystemId::Pc88
            && (slot_id == pc88_media_slots::DRIVE_1 || slot_id == pc88_media_slots::DRIVE_2)
        {
            let storage = open_pc88_disk_storage(path, config.writable_file_backing)?;
            machine.mount_media(slot_id, storage)?;
            continue;
        }
        if config.system == SystemId::Md && slot_id == md_media_slots::SAVE {
            let storage = open_growable_save_storage(path, config.writable_file_backing)?;
            machine.mount_media(slot_id, storage)?;
            continue;
        }
        if config.system == SystemId::Sms && slot_id == sms_media_slots::SAVE {
            let storage = open_growable_save_storage(path, config.writable_file_backing)?;
            machine.mount_media(slot_id, storage)?;
            continue;
        }
        if config.system == SystemId::X68k
            && (slot_id == x68k_media_slots::FDD0 || slot_id == x68k_media_slots::FDD1)
        {
            let storage = open_x68k_disk_storage(path, config.writable_file_backing)?;
            machine.mount_media(slot_id, storage)?;
            continue;
        }
        if config.system == SystemId::X68k && slot_id == x68k_media_slots::HDD0 {
            let storage = open_x68k_hdd_storage(path)?;
            machine.mount_media(slot_id, storage)?;
            continue;
        }
        if config.system == SystemId::Pc98 {
            if slot_id == pc98_media_slots::CDROM {
                let fbs = FileBlockStorage::open_read_only(path)?;
                let storage: Box<dyn BlockStorage> = if fbs.len() > SMALL_MEDIA_RAM_THRESHOLD {
                    Box::new(LruBlockCache::new(fbs, DEFAULT_WASM_CACHE_BLOCKS * 4))
                } else {
                    Box::new(fbs)
                };
                machine.mount_media(slot_id, storage)?;
                continue;
            }
            if slot_id == pc98_media_slots::HDD0 {
                // Keep base `.hdi`/`.nhd`/`.thd` strictly read-only; guest writes land in
                // `CowBlockStorage` and persist to an optional adjacent `.wcov` sidecar.
                let storage = open_media_storage(path)?;
                machine.mount_media(slot_id, storage)?;
                #[cfg(feature = "sys-pc98")]
                if config.writable_file_backing {
                    let sidecar = pc98_cow_sidecar_path(path);
                    if sidecar.is_file() {
                        let overlay = fs::read(&sidecar)?;
                        if let Some(pc98) = machine.as_any_mut().downcast_mut::<Pc98Machine>() {
                            pc98.import_cow_overlay(pc98_media_slots::HDD0, &overlay)?;
                        }
                    }
                }
                continue;
            }
            if slot_id == pc98_media_slots::FDD0 || slot_id == pc98_media_slots::FDD1 {
                let storage = open_media_storage(path)?;
                machine.mount_media(slot_id, storage)?;
                continue;
            }
        }
        if config.system == SystemId::N64 {
            if slot_id == n64_media_slots::CARTRIDGE {
                let storage = open_media_storage(path)?;
                machine.mount_media(slot_id, storage)?;
                continue;
            }
            if matches!(
                slot_id,
                n64_media_slots::SAVE
                    | n64_media_slots::MEMPAK1
                    | n64_media_slots::MEMPAK2
                    | n64_media_slots::MEMPAK3
                    | n64_media_slots::MEMPAK4
            ) {
                let storage = open_growable_save_storage(path, config.writable_file_backing)?;
                machine.mount_media(slot_id, storage)?;
                continue;
            }
        }
        if config.system == SystemId::Dc {
            if slot_id == dc_media_slots::DISC {
                #[cfg(feature = "sys-dc")]
                {
                    mount_dc_disc_path(machine, path)?;
                    continue;
                }
                #[cfg(not(feature = "sys-dc"))]
                {
                    return Err(disabled_system_error(SystemId::Dc, "sys-dc"));
                }
            }
            if matches!(
                slot_id,
                dc_media_slots::VMU_A1
                    | dc_media_slots::VMU_B1
                    | dc_media_slots::VMU_C1
                    | dc_media_slots::VMU_D1
            ) {
                let storage = open_growable_save_storage(path, config.writable_file_backing)?;
                machine.mount_media(slot_id, storage)?;
                continue;
            }
        }
        if config.system == SystemId::Saturn {
            if slot_id == saturn_media_slots::DISC {
                #[cfg(feature = "sys-saturn")]
                {
                    mount_saturn_disc_path(machine, path)?;
                    continue;
                }
                #[cfg(not(feature = "sys-saturn"))]
                {
                    return Err(disabled_system_error(SystemId::Saturn, "sys-saturn"));
                }
            }
            if matches!(
                slot_id,
                saturn_media_slots::BUP_INTERNAL | saturn_media_slots::BUP_CART
            ) {
                let storage = open_growable_save_storage(path, config.writable_file_backing)?;
                machine.mount_media(slot_id, storage)?;
                continue;
            }
        }
        if config.system == SystemId::Sega32x {
            if slot_id == sega32x_media_slots::CARTRIDGE {
                let storage = open_media_storage(path)?;
                machine.mount_media(slot_id, storage)?;
                continue;
            }
            if slot_id == sega32x_media_slots::SAVE {
                let storage = open_growable_save_storage(path, config.writable_file_backing)?;
                machine.mount_media(slot_id, storage)?;
                continue;
            }
        }
        if config.system == SystemId::NeoGeo {
            if slot_id == neogeo_media_slots::CART {
                // Stream large >64 MiB Neo Geo ROM containers via `FileBlockStorage` directly into
                // `sys-neogeo`'s built-in 64 KiB `LruBlockCache` so huge C-ROM/V-ROM sets never copy into RAM.
                let meta = fs::metadata(path)?;
                let storage: Box<dyn BlockStorage> = if meta.len() > SMALL_MEDIA_RAM_THRESHOLD {
                    Box::new(FileBlockStorage::open_read_only(path)?)
                } else {
                    Box::new(MemoryBlockStorage::new_read_only(fs::read(path)?))
                };
                machine.mount_media(slot_id, storage)?;
                continue;
            }
            if matches!(
                slot_id,
                neogeo_media_slots::MEMCARD | neogeo_media_slots::NVRAM
            ) {
                let (cap, fill) = wasmulator_native_engine::default_save_capacity_for_slot(
                    SystemId::NeoGeo,
                    slot_id,
                )
                .unwrap_or((0, 0x00));
                let storage =
                    open_sized_save_storage(path, config.writable_file_backing, cap, fill)?;
                machine.mount_media(slot_id, storage)?;
                continue;
            }
        }
        if config.system == SystemId::Cps {
            if slot_id == cps_media_slots::ROMSET {
                let storage = open_media_storage(path)?;
                machine.mount_media(slot_id, storage)?;
                continue;
            }
            if slot_id == cps_media_slots::EEPROM {
                let (cap, fill) = wasmulator_native_engine::default_save_capacity_for_slot(
                    SystemId::Cps,
                    slot_id,
                )
                .unwrap_or((0, 0xFF));
                let storage =
                    open_sized_save_storage(path, config.writable_file_backing, cap, fill)?;
                machine.mount_media(slot_id, storage)?;
                continue;
            }
        }
        if config.system == SystemId::Ws {
            if slot_id == ws_media_slots::CART {
                let storage = open_media_storage(path)?;
                machine.mount_media(slot_id, storage)?;
                continue;
            }
            if slot_id == ws_media_slots::SRAM {
                let storage = open_growable_save_storage(path, config.writable_file_backing)?;
                machine.mount_media(slot_id, storage)?;
                continue;
            }
        }
        if config.system == SystemId::Ngp {
            if slot_id == ngp_media_slots::CART {
                let storage = open_media_storage(path)?;
                machine.mount_media(slot_id, storage)?;
                continue;
            }
            if slot_id == ngp_media_slots::FLASH {
                let storage = open_growable_save_storage(path, config.writable_file_backing)?;
                machine.mount_media(slot_id, storage)?;
                continue;
            }
        }
        if config.system == SystemId::Vb {
            if slot_id == vb_media_slots::CART {
                let storage = open_media_storage(path)?;
                machine.mount_media(slot_id, storage)?;
                continue;
            }
            if slot_id == vb_media_slots::SRAM {
                let storage = open_growable_save_storage(path, config.writable_file_backing)?;
                machine.mount_media(slot_id, storage)?;
                continue;
            }
        }
        if config.system == SystemId::Dos {
            if slot_id == dos_media_slots::CDROM {
                #[cfg(feature = "sys-dos")]
                {
                    mount_dos_cdrom_path(machine, path)?;
                    continue;
                }
                #[cfg(not(feature = "sys-dos"))]
                {
                    return Err(disabled_system_error(SystemId::Dos, "sys-dos"));
                }
            }
            if slot_id == dos_media_slots::HDD_C {
                let storage = open_media_storage(path)?;
                machine.mount_media(slot_id, storage)?;
                #[cfg(feature = "sys-dos")]
                if config.writable_file_backing {
                    let overlay_path = config
                        .dos_save_path
                        .clone()
                        .unwrap_or_else(|| cow_sidecar_path(path));
                    if overlay_path.is_file() {
                        let overlay = fs::read(&overlay_path)?;
                        if !overlay.is_empty() {
                            if let Some(dos) = downcast_dos_mut(machine) {
                                dos.import_cow_overlay(dos_media_slots::HDD_C, &overlay)?;
                            }
                        }
                    }
                }
                continue;
            }
            if matches!(slot_id, dos_media_slots::FDD_A | dos_media_slots::FDD_B) {
                let storage =
                    open_media_storage_for_slot(path, true, config.writable_file_backing)?;
                machine.mount_media(slot_id, storage)?;
                continue;
            }
            if slot_id == dos_media_slots::EXEC {
                let storage = open_media_storage(path)?;
                machine.mount_media(slot_id, storage)?;
                continue;
            }
        }
        if config.system == SystemId::FmTowns {
            if slot_id == fmtowns_media_slots::CDROM {
                #[cfg(feature = "sys-fmtowns")]
                {
                    mount_fmtowns_cdrom_path(machine, path)?;
                    continue;
                }
                #[cfg(not(feature = "sys-fmtowns"))]
                {
                    return Err(disabled_system_error(SystemId::FmTowns, "sys-fmtowns"));
                }
            }
            if slot_id == fmtowns_media_slots::HDD0 {
                let storage = open_media_storage(path)?;
                machine.mount_media(slot_id, storage)?;
                #[cfg(feature = "sys-fmtowns")]
                if config.writable_file_backing {
                    let save_is_wcov = config.fmtowns_save_path.as_ref().is_some_and(|p| {
                        p.extension()
                            .and_then(|e| e.to_str())
                            .is_some_and(|e| e.eq_ignore_ascii_case("wcov"))
                    });
                    let overlay_path = if save_is_wcov {
                        config.fmtowns_save_path.clone().unwrap()
                    } else {
                        cow_sidecar_path(path)
                    };
                    if overlay_path.is_file() {
                        let overlay = fs::read(&overlay_path)?;
                        if !overlay.is_empty() {
                            if let Some(ft) = downcast_fmtowns_mut(machine) {
                                ft.import_cow_overlay(fmtowns_media_slots::HDD0, &overlay)?;
                            }
                        }
                    }
                }
                continue;
            }
            if matches!(
                slot_id,
                fmtowns_media_slots::FDD0 | fmtowns_media_slots::FDD1
            ) {
                let storage =
                    open_media_storage_for_slot(path, true, config.writable_file_backing)?;
                machine.mount_media(slot_id, storage)?;
                continue;
            }
            if slot_id == fmtowns_media_slots::CMOS {
                if path.is_file() {
                    let bytes = fs::read(path)?;
                    if !bytes.is_empty() {
                        machine.mount_media(
                            slot_id,
                            Box::new(MemoryBlockStorage::new_read_only(bytes)),
                        )?;
                    }
                }
                continue;
            }
        }
        if config.system == SystemId::Mcd {
            if slot_id == mcd_media_slots::DISC {
                #[cfg(feature = "sys-mcd")]
                {
                    mount_mcd_disc_path(machine, path)?;
                    continue;
                }
                #[cfg(not(feature = "sys-mcd"))]
                {
                    return Err(disabled_system_error(SystemId::Mcd, "sys-mcd"));
                }
            }
            if matches!(
                slot_id,
                mcd_media_slots::BRAM_INTERNAL | mcd_media_slots::BRAM_CART
            ) {
                let storage = open_growable_save_storage(path, config.writable_file_backing)?;
                machine.mount_media(slot_id, storage)?;
                continue;
            }
        }
        if config.system == SystemId::C64 {
            if slot_id == c64_media_slots::EASYFLASH {
                if let Some(save_path) = config.c64_save_path.as_deref() {
                    if is_existing_c64_crt_file(save_path) {
                        let storage =
                            open_growable_save_storage(save_path, config.writable_file_backing)?;
                        machine.mount_media(slot_id, storage)?;
                    } else {
                        // Mount base EasyFlash `.crt` read-only so `flush_persistent_storage()`
                        // never clobbers the primary `.crt`; dirty flashes flush lazily to
                        // `config.c64_save_path` via `flush_c64_persistent_media`.
                        let storage = open_media_storage(path)?;
                        machine.mount_media(slot_id, storage)?;
                    }
                } else {
                    let storage =
                        open_media_storage_for_slot(path, true, config.writable_file_backing)?;
                    machine.mount_media(slot_id, storage)?;
                }
                continue;
            }
            if slot_id == c64_media_slots::DISK8 {
                let has_easyflash_binding = media_bindings
                    .iter()
                    .any(|&(s, _)| s == c64_media_slots::EASYFLASH);
                if let Some(save_path) = config.c64_save_path.as_deref() {
                    if !has_easyflash_binding && is_c64_disk_save_ext(save_path) {
                        if save_path.is_file()
                            && fs::metadata(save_path)
                                .map(|m| m.len() > 0)
                                .unwrap_or(false)
                        {
                            let storage = open_media_storage_for_slot(
                                save_path,
                                true,
                                config.writable_file_backing,
                            )?;
                            machine.mount_media(slot_id, storage)?;
                        } else {
                            // Keep base `.d64`/`.g64` untouched on disk while remaining writable
                            // in-guest; dirty disk writes flush to `save_path`.
                            let bytes = fs::read(path)?;
                            machine.mount_media(
                                slot_id,
                                Box::new(MemoryBlockStorage::new_writable(bytes)),
                            )?;
                        }
                        continue;
                    }
                }
                let storage =
                    open_media_storage_for_slot(path, true, config.writable_file_backing)?;
                machine.mount_media(slot_id, storage)?;
                continue;
            }
            let storage = open_media_storage(path)?;
            machine.mount_media(slot_id, storage)?;
            continue;
        }
        if config.system == SystemId::Amiga {
            if matches!(slot_id, amiga_media_slots::DF0..=amiga_media_slots::DF3) {
                let storage =
                    open_media_storage_for_slot(path, true, config.writable_file_backing)?;
                machine.mount_media(slot_id, storage)?;
                continue;
            }
            if slot_id == amiga_media_slots::HDF0 {
                let storage = open_x68k_hdd_storage(path)?;
                machine.mount_media(slot_id, storage)?;
                #[cfg(feature = "sys-amiga")]
                if config.writable_file_backing {
                    let overlay_path = config
                        .amiga_save_path
                        .clone()
                        .unwrap_or_else(|| cow_sidecar_path(path));
                    if overlay_path.is_file() {
                        let overlay = fs::read(&overlay_path)?;
                        if !overlay.is_empty() {
                            if let Some(amiga) = machine.as_any_mut().downcast_mut::<AmigaMachine>()
                            {
                                if let Err(err) =
                                    amiga.import_cow_overlay(amiga_media_slots::HDF0, &overlay)
                                {
                                    eprintln!(
                                        "warning: ignoring corrupt/mismatched Amiga WCOV overlay '{}': {err}; resetting to clean empty overlay",
                                        overlay_path.display()
                                    );
                                    let _ = amiga.import_cow_overlay(amiga_media_slots::HDF0, &[]);
                                }
                            }
                        }
                    }
                }
                continue;
            }
        }
        if config.system == SystemId::Coleco {
            if slot_id == coleco_media_slots::CARTRIDGE {
                let storage = open_media_storage(path)?;
                machine.mount_media(slot_id, storage)?;
                continue;
            }
            if slot_id == coleco_media_slots::SAVE {
                let storage = open_growable_save_storage(path, config.writable_file_backing)?;
                machine.mount_media(slot_id, storage)?;
                continue;
            }
        }
        if config.system == SystemId::Atari {
            if slot_id == atari_media_slots::CARTRIDGE {
                let storage = open_media_storage(path)?;
                machine.mount_media(slot_id, storage)?;
                continue;
            }
            if slot_id == atari_media_slots::HSC_NVRAM {
                let storage =
                    open_sized_save_storage(path, config.writable_file_backing, 4 * 1024, 0xFF)?;
                machine.mount_media(slot_id, storage)?;
                continue;
            }
            if slot_id == atari_media_slots::SAVEKEY_EEPROM {
                let storage =
                    open_sized_save_storage(path, config.writable_file_backing, 32 * 1024, 0xFF)?;
                machine.mount_media(slot_id, storage)?;
                continue;
            }
        }
        if config.system == SystemId::Lynx {
            if slot_id == lynx_media_slots::CART {
                let storage = open_media_storage(path)?;
                machine.mount_media(slot_id, storage)?;
                continue;
            }
            if slot_id == lynx_media_slots::EEPROM {
                let storage = open_growable_save_storage(path, config.writable_file_backing)?;
                machine.mount_media(slot_id, storage)?;
                continue;
            }
        }
        let slot_writable = desc
            .media_slots
            .iter()
            .find(|s| s.slot_id == slot_id)
            .is_some_and(|s| s.writable);
        let storage =
            open_media_storage_for_slot(path, slot_writable, config.writable_file_backing)?;
        machine.mount_media(slot_id, storage)?;
    }

    // 3b. On PC-8801, apply any explicit multi-disk `.d88` sub-disk indices for Drive 1 / Drive 2.
    //     Diskless `run` stays cleanly diskless (boots HLE N88-BASIC or BYO N88-BASIC directly;
    //     synthetic smoke `.d88` auto-mount lives exclusively in `bench`).
    #[cfg(feature = "sys-pc88")]
    if config.system == SystemId::Pc88 {
        if let Some(pc88) = machine.as_any_mut().downcast_mut::<Pc88Machine>() {
            if let Some(idx) = config.pc88_disk_index {
                pc88.select_disk(pc88_media_slots::DRIVE_1, idx)?;
            }
            if let Some(idx) = config.pc88_disk2_index {
                pc88.select_disk(pc88_media_slots::DRIVE_2, idx)?;
            }
        }
    }

    // 3c. On Sharp X68000 / X68030, import any existing `--save` sparse CoW `WCOV` overlay
    //     or 16 KiB battery-backed SRAM file after all FDD/HDD media slots are mounted.
    #[cfg(feature = "sys-x68k")]
    if config.system == SystemId::X68k {
        if let Some(save_path) = &config.x68k_save_path {
            if save_path.is_file() {
                let bytes = fs::read(save_path)?;
                let x68k = machine
                    .as_any_mut()
                    .downcast_mut::<X68kMachine>()
                    .ok_or_else(|| {
                        CliError::InvalidArgument(String::from(
                            "X68k --save requires an X68kMachine instance",
                        ))
                    })?;
                if bytes.len() >= WCOV_HEADER_LEN && bytes[..4] == WCOV_MAGIC {
                    x68k.import_cow_overlay(&bytes)?;
                } else if bytes.len() == X68K_SRAM_BYTES {
                    x68k.bus_mut().sram.copy_from_slice(&bytes);
                } else {
                    return Err(CliError::InvalidArgument(format!(
                        "unsupported X68k --save file '{}' ({} bytes; expected WCOV overlay or {}-byte SRAM)",
                        save_path.display(),
                        bytes.len(),
                        X68K_SRAM_BYTES
                    )));
                }
            }
        }
    }

    // 3d. On PC-98, apply any explicit multi-disk `.d88` sub-disk indices for FDD0 / FDD1.
    //     Diskless `run` stays cleanly diskless (boots HLE BIOS JIS Kanji welcome screen directly;
    //     synthetic smoke `.fdi` fallback lives exclusively in `bench`).
    #[cfg(feature = "sys-pc98")]
    if config.system == SystemId::Pc98 {
        if let Some(pc98) = machine.as_any_mut().downcast_mut::<Pc98Machine>() {
            if let Some(idx) = config.pc98_disk_index {
                pc98.select_disk(pc98_media_slots::FDD0, idx)?;
            }
            if let Some(idx) = config.pc98_disk2_index {
                pc98.select_disk(pc98_media_slots::FDD1, idx)?;
            }
        }
    }

    // 3e. On FM Towns, import any existing `--save` CMOS file when mounted via `fmtowns_save_path`.
    #[cfg(feature = "sys-fmtowns")]
    if config.system == SystemId::FmTowns {
        if let Some(save_path) = &config.fmtowns_save_path {
            let is_wcov = save_path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("wcov"));
            if !is_wcov && save_path.is_file() {
                let bytes = fs::read(save_path)?;
                if !bytes.is_empty() {
                    machine.mount_media(
                        fmtowns_media_slots::CMOS,
                        Box::new(MemoryBlockStorage::new_read_only(bytes)),
                    )?;
                }
            }
        }
    }

    // 3f. On Commodore 64, if `--save` points to an existing valid EasyFlash `.crt` and neither
    //     slot 0 nor slot 4 was already mounted, mount it via growable save storage; a non-existent
    //     `--save` file stays deferred (no ENOENT) and is lazily created if EasyFlash becomes dirty.
    #[cfg(feature = "sys-c64")]
    if config.system == SystemId::C64 {
        if let Some(save_path) = config.c64_save_path.as_deref() {
            let has_cart_slot = media_bindings.iter().any(|&(s, _)| {
                matches!(s, c64_media_slots::CARTRIDGE | c64_media_slots::EASYFLASH)
            });
            if !has_cart_slot && is_existing_c64_crt_file(save_path) {
                let storage = open_growable_save_storage(save_path, config.writable_file_backing)?;
                machine.mount_media(c64_media_slots::EASYFLASH, storage)?;
            }
        }
    }

    // 4. Validate that every required media slot for this system was provided.
    //    PSX ships a built-in clean-room synthetic smoke `PS-X EXE` (and can boot BYO `psx-bios`
    //    without a disc), so allow omitting slot 0 on PSX just like PSP.
    for slot in desc.media_slots {
        if (config.system == SystemId::Psx && slot.slot_id == psx_media_slots::DISC)
            || (config.system == SystemId::Md && slot.slot_id == md_media_slots::CARTRIDGE)
            || (config.system == SystemId::Sms && slot.slot_id == sms_media_slots::CARTRIDGE)
            || (config.system == SystemId::N64 && slot.slot_id == n64_media_slots::CARTRIDGE)
            || (config.system == SystemId::Dc && slot.slot_id == dc_media_slots::DISC)
            || (config.system == SystemId::Saturn && slot.slot_id == saturn_media_slots::DISC)
            || (config.system == SystemId::Sega32x
                && slot.slot_id == sega32x_media_slots::CARTRIDGE)
            || (config.system == SystemId::NeoGeo && slot.slot_id == neogeo_media_slots::CART)
            || (config.system == SystemId::Cps && slot.slot_id == cps_media_slots::ROMSET)
            || (config.system == SystemId::Ws && slot.slot_id == ws_media_slots::CART)
            || (config.system == SystemId::Ngp && slot.slot_id == ngp_media_slots::CART)
            || (config.system == SystemId::Vb && slot.slot_id == vb_media_slots::CART)
            || (config.system == SystemId::Mcd && slot.slot_id == mcd_media_slots::DISC)
            || (config.system == SystemId::Coleco && slot.slot_id == coleco_media_slots::CARTRIDGE)
            || (config.system == SystemId::Atari && slot.slot_id == atari_media_slots::CARTRIDGE)
            || (config.system == SystemId::Lynx && slot.slot_id == lynx_media_slots::CART)
        {
            continue;
        }
        if slot.required && !media_bindings.iter().any(|&(s, _)| s == slot.slot_id) {
            return Err(CliError::InvalidArgument(format!(
                "missing required media for '{}' slot {} ('{}'); pass --media <path>",
                desc.id, slot.slot_id, slot.name
            )));
        }
    }

    // 5. On MSX, PC-8801, Sharp X68000/X68030, PC-98, DOS, FM Towns, C64, and Amiga, perform a
    //    clean hard reset after all firmware, multi-slot media, and CoW/SRAM/CMOS overlays are
    //    mounted so sessions boot cleanly from the mounted assets. Skip a redundant reset when
    //    DOS direct EXEC (slot 4) or C64 direct PRG (slot 3) already triggered its post-mount boot.
    let dos_mounted_exec = config.system == SystemId::Dos
        && media_bindings
            .iter()
            .any(|&(s, _)| s == dos_media_slots::EXEC);
    let c64_mounted_prg = config.system == SystemId::C64
        && media_bindings
            .iter()
            .any(|&(s, _)| s == c64_media_slots::PRG);
    if matches!(
        config.system,
        SystemId::Msx
            | SystemId::Pc88
            | SystemId::X68k
            | SystemId::Pc98
            | SystemId::Dos
            | SystemId::FmTowns
            | SystemId::C64
            | SystemId::Amiga
    ) && !dos_mounted_exec
        && !c64_mounted_prg
    {
        machine.reset(ResetKind::Hard);
    }

    Ok(())
}

/// Persists Sharp X68000 / X68030 `--save` files (sparse `WCOV` v1 CoW HDD overlay or 16 KiB
/// battery-backed SRAM) when `config.writable_file_backing` is `true`.
///
/// Must be called before `machine.flush_persistent_storage()` so dirty CoW blocks are exported
/// cleanly while `FDD0`/`FDD1` floppies flush via `flush_persistent_storage()`.
pub fn flush_x68k_persistent_save(
    machine: &mut dyn CliMachine,
    config: &MachineLaunchConfig,
) -> Result<(), CliError> {
    if config.system != SystemId::X68k || !config.writable_file_backing {
        return Ok(());
    }
    let Some(save_path) = &config.x68k_save_path else {
        return Ok(());
    };
    #[cfg(feature = "sys-x68k")]
    {
        let Some(x68k) = machine.as_any_mut().downcast_mut::<X68kMachine>() else {
            return Ok(());
        };
        let is_sram_ext = save_path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("srm") || e.eq_ignore_ascii_case("sram"));
        if is_sram_ext {
            if let Some(parent) = save_path.parent() {
                if !parent.as_os_str().is_empty() {
                    fs::create_dir_all(parent)?;
                }
            }
            fs::write(save_path, &x68k.bus().sram)?;
            return Ok(());
        }
        if x68k.bus().hdd.is_mounted() {
            let had_dirty = x68k.bus().hdd.is_dirty();
            let wcov = x68k.export_cow_overlay();
            if !wcov.is_empty() && (had_dirty || wcov.len() > WCOV_HEADER_LEN || save_path.exists())
            {
                if let Some(parent) = save_path.parent() {
                    if !parent.as_os_str().is_empty() {
                        fs::create_dir_all(parent)?;
                    }
                }
                fs::write(save_path, wcov)?;
            }
        }
    }
    #[cfg(not(feature = "sys-x68k"))]
    {
        let _ = (machine, save_path);
    }
    Ok(())
}

/// Normalizes and adds a single CLI/TUI cheat code into `engine`.
///
/// For `SystemId::Snes`, accepts:
/// - Raw RAM freeze (`0010:8:AB`, `0010:AB`, `7E0010:AB`, `01:0010:16:1234`)
/// - Pro Action Replay (`AAAAAAVV` e.g. `7E0DBE63`, `7Exxxx:vv` e.g. `7E0DBE:63`, or 6-hex
///   shorthand `AAAAVV` implying WRAM bank `$7E`, e.g. `0DBE63` -> `7E0DBE63`)
/// - SNES Game Genie (`XXXX-XXXX` via `SnesGameGenieDecoder`, e.g. `3C6D-4DDD`)
pub fn add_cli_cheat(
    engine: &mut CheatEngine,
    system: SystemId,
    name: impl Into<String>,
    raw: &str,
) -> Result<u32, CliError> {
    let trimmed = raw.trim();
    if system == SystemId::Snes
        && !trimmed.contains(':')
        && !trimmed.contains('-')
        && trimmed.len() == 6
        && trimmed.chars().all(|c| c.is_ascii_hexdigit())
    {
        // Shorthand 6-hex SNES Pro Action Replay (`AAAAVV`) defaults to WRAM bank `$7E`.
        let expanded = format!("7E{trimmed}");
        let kind = CheatEngine::decode_for_system(system, &expanded)?;
        let id = engine.table_mut().add(CheatEntry {
            id: 0,
            name: name.into(),
            raw_code: trimmed.to_string(),
            enabled: true,
            kind,
        });
        return Ok(id);
    }
    Ok(engine.parse_and_add(system, name, trimmed)?)
}

/// Parses `--cheats` arguments (comma/semicolon-separated specs, Action Replay DS scripts,
/// or `@path` cheat files) into a populated [`CheatEngine`].
pub fn parse_cheat_specs(system: SystemId, specs: &[String]) -> Result<CheatEngine, CliError> {
    let mut engine = CheatEngine::new();
    let mut idx = 1usize;

    let mut raw_entries = Vec::new();
    for spec in specs {
        let trimmed = spec.trim();
        if let Some(file_path) = trimmed.strip_prefix('@') {
            let content = fs::read_to_string(file_path)?;
            if matches!(
                system,
                SystemId::Nds
                    | SystemId::Gba
                    | SystemId::Psx
                    | SystemId::N64
                    | SystemId::Dc
                    | SystemId::Saturn
                    | SystemId::Sega32x
                    | SystemId::Mcd
            ) {
                // Keep contiguous multi-line ARDS / GBA / PSX GameShark blocks intact so slide,
                // offset, conditional, and multi-byte patch opcodes decode together; flush on
                // blank lines or Raw `:` entries.
                let mut ards_block = Vec::new();
                for line in content.lines() {
                    let line = line.split('#').next().unwrap_or("").trim();
                    if line.is_empty() {
                        if !ards_block.is_empty() {
                            raw_entries.push(ards_block.join("\n"));
                            ards_block.clear();
                        }
                    } else if line.contains(':') {
                        if !ards_block.is_empty() {
                            raw_entries.push(ards_block.join("\n"));
                            ards_block.clear();
                        }
                        raw_entries.push(line.to_string());
                    } else {
                        ards_block.push(line.to_string());
                    }
                }
                if !ards_block.is_empty() {
                    raw_entries.push(ards_block.join("\n"));
                }
            } else if system == SystemId::Psp {
                // Keep contiguous multi-line CWCheat blocks intact so pointer/multi-write/
                // conditional opcodes (`0x4`/`0x6`/`0x8`/`0xD`/`0xE`) decode together; flush on
                // blank lines, `_C0`/`_C1` cheat boundaries, or Raw `:` entries.
                let mut cw_block: Vec<String> = Vec::new();
                let flush_cw = |block: &mut Vec<String>, out: &mut Vec<String>| {
                    let has_code_line = block.iter().any(|l| {
                        let b = l.as_bytes();
                        !(b.len() >= 2
                            && b[0] == b'_'
                            && matches!(
                                b[1],
                                b'S' | b's' | b'G' | b'g' | b'C' | b'c' | b'N' | b'n'
                            ))
                    });
                    if has_code_line {
                        out.push(block.join("\n"));
                    }
                    block.clear();
                };
                for line in content.lines() {
                    let line = line
                        .split("//")
                        .next()
                        .unwrap_or("")
                        .split('#')
                        .next()
                        .unwrap_or("")
                        .trim();
                    if line.is_empty() {
                        flush_cw(&mut cw_block, &mut raw_entries);
                        continue;
                    }
                    let b = line.as_bytes();
                    if b.len() >= 2 && b[0] == b'_' && matches!(b[1], b'C' | b'c') {
                        flush_cw(&mut cw_block, &mut raw_entries);
                        continue;
                    }
                    if b.len() >= 2
                        && b[0] == b'_'
                        && matches!(b[1], b'S' | b's' | b'G' | b'g' | b'N' | b'n')
                    {
                        continue;
                    }
                    if line.contains(':') {
                        flush_cw(&mut cw_block, &mut raw_entries);
                        raw_entries.push(line.to_string());
                    } else {
                        cw_block.push(line.to_string());
                    }
                }
                flush_cw(&mut cw_block, &mut raw_entries);
            } else {
                for line in content.lines() {
                    let line = line.split('#').next().unwrap_or("").trim();
                    if !line.is_empty() {
                        raw_entries.push(line.to_string());
                    }
                }
            }
        } else if matches!(
            system,
            SystemId::Nds
                | SystemId::Psp
                | SystemId::Gba
                | SystemId::Psx
                | SystemId::N64
                | SystemId::Dc
                | SystemId::Saturn
                | SystemId::Sega32x
                | SystemId::Mcd
        ) {
            for comma_part in trimmed.split(',') {
                let comma_part = comma_part.trim();
                if comma_part.is_empty() {
                    continue;
                }
                if !comma_part.contains(':') {
                    // Preserve `;` and newlines inside multi-line ARDS / CWCheat scripts.
                    raw_entries.push(comma_part.to_string());
                } else {
                    // Mixed or Raw `;`-separated entries: group consecutive non-Raw lines.
                    let mut script_group = Vec::new();
                    for semi_part in comma_part.split(';') {
                        let semi_part = semi_part.trim();
                        if semi_part.is_empty() {
                            continue;
                        }
                        if semi_part.contains(':') {
                            if !script_group.is_empty() {
                                raw_entries.push(script_group.join("; "));
                                script_group.clear();
                            }
                            raw_entries.push(semi_part.to_string());
                        } else {
                            script_group.push(semi_part.to_string());
                        }
                    }
                    if !script_group.is_empty() {
                        raw_entries.push(script_group.join("; "));
                    }
                }
            }
        } else {
            for part in trimmed.split([',', ';']) {
                let part = part.trim();
                if !part.is_empty() {
                    raw_entries.push(part.to_string());
                }
            }
        }
    }

    for entry in raw_entries {
        add_cli_cheat(&mut engine, system, format!("CLI Cheat #{idx}"), &entry)?;
        idx += 1;
    }
    Ok(engine)
}

/// Builds a clean-room 32 KiB LoROM synthetic SNES smoke ROM used as a fallback by
/// `wasmulator bench --system snes` when no external `--media` ROM path is supplied.
///
/// Exercises real 65C816 native mode, General DMA VRAM/CGRAM uploads, PPU Mode 0 BG1 tilemap
/// rendering, VBlank NMI scrolling (`BG1HOFS`), and `WAI`-synchronized frame pacing.
#[cfg(feature = "sys-snes")]
pub fn build_snes_bench_smoke_rom() -> Vec<u8> {
    let mut rom = vec![0xEAu8; 0x8000];
    let hdr = 0x7FC0usize;

    // 21-byte internal title
    let title = b"WASMULATOR BENCH SMOKE";
    rom[hdr..hdr + 21].copy_from_slice(&title[..21]);
    rom[hdr + 0x15] = 0x30; // FastLoROM
    rom[hdr + 0x16] = 0x00; // ROM only
    rom[hdr + 0x17] = 0x05; // 32 KiB
    rom[hdr + 0x18] = 0x00; // No SRAM
    rom[hdr + 0x19] = 0x01; // North America (NTSC)
    rom[hdr + 0x1A] = 0x00;
    rom[hdr + 0x1B] = 0x00;

    // Reset vector -> $8000, NMI -> $8100, IRQ -> $8140
    for off in [0x2A, 0x3A] {
        rom[hdr + off..hdr + off + 2].copy_from_slice(&0x8100u16.to_le_bytes());
    }
    for off in [0x2E, 0x3E] {
        rom[hdr + off..hdr + off + 2].copy_from_slice(&0x8140u16.to_le_bytes());
    }
    rom[hdr + 0x3C..hdr + 0x3E].copy_from_slice(&0x8000u16.to_le_bytes());

    // Checkerboard 2bpp tile (16 bytes) at $00:9000 (ROM offset 0x1000)
    let tile: [u8; 16] = [
        0xF0, 0x0F, 0xF0, 0x0F, 0xF0, 0x0F, 0xF0, 0x0F, 0x0F, 0xF0, 0x0F, 0xF0, 0x0F, 0xF0, 0x0F,
        0xF0,
    ];
    rom[0x1000..0x1010].copy_from_slice(&tile);

    // 4-color BGR555 palette at $00:9020 (ROM offset 0x1020)
    let palette: [u8; 8] = [
        0x00, 0x04, // Color 0: dark blue
        0x1F, 0x00, // Color 1: red
        0xE0, 0x03, // Color 2: green
        0xFF, 0x7F, // Color 3: white
    ];
    rom[0x1020..0x1028].copy_from_slice(&palette);

    // Reset routine at $00:8000 (ROM offset 0x0000)
    #[rustfmt::skip]
    let reset_code: &[u8] = &[
        0x78, 0x18, 0xFB, 0xE2, 0x30, // SEI; CLC; XCE; SEP #$30 (8-bit A/X/Y native)
        0xA9, 0x01, 0x8D, 0x0D, 0x42, // MEMSEL = FastROM
        0xA9, 0x80, 0x8D, 0x00, 0x21, // INIDISP = forced blank
        0xA9, 0x00, 0x8D, 0x05, 0x21, // BGMODE = 0
        0xA9, 0x04, 0x8D, 0x07, 0x21, // BG1SC = $04 (map @$0400)
        0xA9, 0x00, 0x8D, 0x0B, 0x21, // BG12NBA = $00 (chr @$0000)
        0xA9, 0x01, 0x8D, 0x2C, 0x21, // TM = BG1
        // GDMA ch0: 16B tile from $00:9000 -> VRAM $0000
        0xA9, 0x80, 0x8D, 0x15, 0x21, // VMAIN = $80
        0x9C, 0x16, 0x21, 0x9C, 0x17, 0x21, // VMADD = $0000
        0xA9, 0x01, 0x8D, 0x00, 0x43, // DMAP0 = mode 1
        0xA9, 0x18, 0x8D, 0x01, 0x43, // BBAD0 = $18 ($2118)
        0xA9, 0x00, 0x8D, 0x02, 0x43, // A1T0L = $00
        0xA9, 0x90, 0x8D, 0x03, 0x43, // A1T0H = $90
        0x9C, 0x04, 0x43,             // A1B0  = $00
        0xA9, 0x10, 0x8D, 0x05, 0x43, // DAS0L = 16
        0x9C, 0x06, 0x43,             // DAS0H = 0
        0xA9, 0x01, 0x8D, 0x0B, 0x42, // MDMAEN = ch0
        // GDMA ch0: 8B palette from $00:9020 -> CGRAM $00
        0x9C, 0x21, 0x21,             // CGADD = 0
        0x9C, 0x00, 0x43,             // DMAP0 = mode 0
        0xA9, 0x22, 0x8D, 0x01, 0x43, // BBAD0 = $22 ($2122)
        0xA9, 0x20, 0x8D, 0x02, 0x43, // A1T0L = $20
        0xA9, 0x90, 0x8D, 0x03, 0x43, // A1T0H = $90
        0x9C, 0x04, 0x43,             // A1B0  = $00
        0xA9, 0x08, 0x8D, 0x05, 0x43, // DAS0L = 8
        0x9C, 0x06, 0x43,             // DAS0H = 0
        0xA9, 0x01, 0x8D, 0x0B, 0x42, // MDMAEN = ch0
        // Unblank screen & enable VBlank NMI + Auto-Joypad
        0xA9, 0x0F, 0x8D, 0x00, 0x21, // INIDISP = $0F
        0xA9, 0x81, 0x8D, 0x00, 0x42, // NMITIMEN = NMI | Auto-Joypad
        0xCB,                         // WAI
        0x80, 0xFD,                   // BRA -3
    ];
    rom[0x0000..reset_code.len()].copy_from_slice(reset_code);

    // NMI handler at $00:8100 (ROM offset 0x0100): ack RDNMI, scroll BG1HOFS by frame counter
    #[rustfmt::skip]
    let nmi_code: &[u8] = &[
        0xAD, 0x10, 0x42, // LDA RDNMI
        0xE6, 0x00,       // INC $00
        0xA5, 0x00,       // LDA $00
        0x8D, 0x0D, 0x21, // STA BG1HOFS (lo)
        0x9C, 0x0D, 0x21, // STZ BG1HOFS (hi)
        0x40,             // RTI
    ];
    rom[0x0100..0x0100 + nmi_code.len()].copy_from_slice(nmi_code);

    // IRQ handler at $00:8140 (ROM offset 0x0140): RTI
    rom[0x0140] = 0x40;

    // Finalize valid SNES checksum & complement
    rom[hdr + 0x1C] = 0xFF;
    rom[hdr + 0x1D] = 0xFF;
    rom[hdr + 0x1E] = 0x00;
    rom[hdr + 0x1F] = 0x00;
    let sum = compute_snes_checksum(&rom);
    let comp = !sum;
    rom[hdr + 0x1C..hdr + 0x1E].copy_from_slice(&comp.to_le_bytes());
    rom[hdr + 0x1E..hdr + 0x20].copy_from_slice(&sum.to_le_bytes());
    rom
}

/// Minimal clean-room ARMv4T/ARMv5TE machine-code emitter for synthetic NDS & GBA bench smoke ROMs.
#[cfg(any(feature = "sys-nds", feature = "sys-gba"))]
struct MiniArmAsm {
    base: u32,
    words: Vec<u32>,
    lit_patches: Vec<(usize, u32)>,
}

#[cfg(any(feature = "sys-nds", feature = "sys-gba"))]
impl MiniArmAsm {
    fn new(base: u32) -> Self {
        Self {
            base,
            words: Vec::new(),
            lit_patches: Vec::new(),
        }
    }

    fn pc(&self) -> u32 {
        self.base + (self.words.len() as u32) * 4
    }

    fn emit(&mut self, w: u32) {
        self.words.push(w);
    }

    fn mov_imm(&mut self, rd: u32, imm8: u8) {
        self.emit(0xE3A0_0000 | (rd << 12) | u32::from(imm8));
    }

    fn ldr_lit(&mut self, rd: u32, val: u32) {
        let idx = self.words.len();
        self.lit_patches.push((idx, val));
        self.emit(0xE59F_0000 | (rd << 12));
    }

    fn add_imm(&mut self, rd: u32, rn: u32, imm8: u8) {
        self.emit(0xE280_0000 | (rn << 16) | (rd << 12) | u32::from(imm8));
    }

    fn and_imm(&mut self, rd: u32, rn: u32, imm8: u8) {
        self.emit(0xE200_0000 | (rn << 16) | (rd << 12) | u32::from(imm8));
    }

    fn str32(&mut self, rd: u32, rn: u32, off12: u16) {
        self.emit(0xE580_0000 | (rn << 16) | (rd << 12) | u32::from(off12 & 0xFFF));
    }

    fn ldr32(&mut self, rd: u32, rn: u32, off12: u16) {
        self.emit(0xE590_0000 | (rn << 16) | (rd << 12) | u32::from(off12 & 0xFFF));
    }

    fn str16(&mut self, rd: u32, rn: u32, off8: u8) {
        let hi = u32::from(off8 >> 4);
        let lo = u32::from(off8 & 0xF);
        self.emit(0xE1C0_00B0 | (rn << 16) | (rd << 12) | (hi << 8) | lo);
    }

    fn swi(&mut self, num: u8) {
        self.emit(0xEF00_0000 | (u32::from(num) << 16));
    }

    fn b_cond(&mut self, cond: u32, target: u32) {
        let cur_pc = self.pc();
        let diff = (target as i64 - (cur_pc as i64 + 8)) >> 2;
        self.emit(((cond & 0xF) << 28) | 0x0A00_0000 | ((diff as u32) & 0x00FF_FFFF));
    }

    fn b(&mut self, target: u32) {
        self.b_cond(0xE, target);
    }

    fn bne(&mut self, target: u32) {
        self.b_cond(0x1, target);
    }

    fn finish(mut self) -> Vec<u8> {
        let patches = std::mem::take(&mut self.lit_patches);
        for (ins_idx, val) in patches {
            let lit_idx = self.words.len();
            self.words.push(val);
            let ins_pc = self.base + (ins_idx as u32) * 4 + 8;
            let lit_addr = self.base + (lit_idx as u32) * 4;
            let off = lit_addr - ins_pc;
            debug_assert!(off < 4096);
            self.words[ins_idx] |= off;
        }
        let mut bytes = Vec::with_capacity(self.words.len() * 4);
        for w in self.words {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        bytes
    }
}

/// Builds a clean-room synthetic dual-CPU ARM9+ARM7 `.nds` homebrew ROM used as a fallback by
/// `wasmulator bench --system nds` when no external `--media` ROM path is supplied.
///
/// Exercises real ARM946E-S & ARM7TDMI execution, dual-screen Engine A & Engine B 2D palettes,
/// GX 3D triangle submission (`WGP1` `SHADER_NDS_3D`), and `SWI 0x05` (`VBlankIntrWait`) pacing.
#[cfg(feature = "sys-nds")]
pub fn build_nds_bench_smoke_rom() -> Vec<u8> {
    let arm9_base = 0x0200_0000u32;
    let arm7_base = 0x0238_0000u32;

    // ---- ARM946E-S program ----
    let mut a9 = MiniArmAsm::new(arm9_base);
    // Engine A backdrop = dark blue (0x5000), Engine B backdrop = emerald green (0x0320)
    a9.ldr_lit(0, 0x0500_0000);
    a9.ldr_lit(1, 0x5000);
    a9.str16(1, 0, 0);
    a9.ldr_lit(0, 0x0500_0400);
    a9.ldr_lit(1, 0x0320);
    a9.str16(1, 0, 0);

    // Engine A DISPCNT = Mode 0 | BG0 | BG0_3D (`0x0001_0108`), Engine B = Mode 0 (`0x0001_0000`)
    a9.ldr_lit(0, 0x0400_0000);
    a9.ldr_lit(1, 0x0001_0108);
    a9.str32(1, 0, 0);
    a9.mov_imm(1, 1 << 3);
    a9.str16(1, 0, 4); // DISPSTAT9 VBlank IRQ enable
    a9.ldr_lit(0, 0x0400_1000);
    a9.ldr_lit(1, 0x0001_0000);
    a9.str32(1, 0, 0);

    // Enable VBlank IRQ bit in IE9 (`$0400_0210`)
    a9.ldr_lit(0, 0x0400_0210);
    a9.mov_imm(1, 1);
    a9.str32(1, 0, 0);

    // Configure GX 3D identity matrices & 256×192 viewport
    a9.ldr_lit(4, 0x0400_0400);
    a9.mov_imm(2, 0);
    a9.str32(2, 4, 0x10 << 2); // MTX_MODE = Projection
    a9.str32(2, 4, 0x15 << 2); // MTX_IDENTITY
    a9.mov_imm(1, 2);
    a9.str32(1, 4, 0x10 << 2); // MTX_MODE = Pos+Vec
    a9.str32(2, 4, 0x15 << 2); // MTX_IDENTITY
    a9.ldr_lit(1, (191 << 24) | (255 << 16));
    a9.str32(1, 4, 0x60 << 2); // VIEWPORT 0,0..255,191

    // Per-frame ARM9 loop: small ALU workload + animated GX 3D triangle + SWAP_BUFFERS + VBlankIntrWait
    let loop9 = a9.pc();
    a9.ldr_lit(6, 0x0210_0000);
    a9.ldr32(5, 6, 0);
    a9.add_imm(5, 5, 1);
    a9.str32(5, 6, 0);

    a9.mov_imm(7, 160);
    let work9 = a9.pc();
    a9.add_imm(8, 8, 1);
    a9.emit(0xE257_7001); // SUBS R7, R7, #1
    a9.bne(work9);

    // Vary Engine B backdrop subtly each frame so dual-screen hash evolves deterministically
    a9.ldr_lit(0, 0x0500_0400);
    a9.and_imm(1, 5, 0x1F);
    a9.ldr_lit(3, 0x0320);
    a9.emit(0xE181_1003); // ORR R1, R1, R3
    a9.str16(1, 0, 0);

    // Submit 1 untextured GX triangle + SWAP_BUFFERS
    a9.str32(2, 4, 0x40 << 2); // BEGIN_VTXS (Triangles)
    a9.and_imm(3, 5, 0x1F);
    a9.str32(3, 4, 0x20 << 2); // COLOR
    a9.ldr_lit(3, (31 << 16) | (3 << 6)); // POLYGON_ATTR: alpha=31, front+back
    a9.str32(3, 4, 0x29 << 2);
    a9.ldr_lit(
        3,
        ((-1536i16 as u16) as u32) | (((-1536i16 as u16) as u32) << 16),
    );
    a9.str32(3, 4, 0x23 << 2);
    a9.str32(2, 4, 0x23 << 2);
    a9.ldr_lit(
        3,
        ((1536i16 as u16) as u32) | (((-1536i16 as u16) as u32) << 16),
    );
    a9.str32(3, 4, 0x23 << 2);
    a9.str32(2, 4, 0x23 << 2);
    a9.ldr_lit(3, ((1536i16 as u16) as u32) << 16);
    a9.str32(3, 4, 0x23 << 2);
    a9.str32(2, 4, 0x23 << 2);
    a9.str32(2, 4, 0x41 << 2); // END_VTXS
    a9.str32(2, 4, 0x50 << 2); // SWAP_BUFFERS
    a9.swi(0x05); // VBlankIntrWait
    a9.b(loop9);
    let arm9_code = a9.finish();

    // ---- ARM7TDMI program ----
    let mut a7 = MiniArmAsm::new(arm7_base);
    a7.ldr_lit(0, 0x0400_0004);
    a7.mov_imm(1, 1 << 3);
    a7.str16(1, 0, 0); // DISPSTAT7 VBlank IRQ enable
    a7.ldr_lit(0, 0x0400_0210);
    a7.mov_imm(1, 1);
    a7.str32(1, 0, 0); // IE7 = VBlank

    let loop7 = a7.pc();
    a7.ldr_lit(6, 0x0210_0004);
    a7.ldr32(1, 6, 0);
    a7.add_imm(1, 1, 1);
    a7.str32(1, 6, 0);
    a7.mov_imm(7, 48);
    let work7 = a7.pc();
    a7.emit(0xE257_7001); // SUBS R7, R7, #1
    a7.bne(work7);
    a7.swi(0x05); // VBlankIntrWait
    a7.b(loop7);
    let arm7_code = a7.finish();

    // Assemble clean-room 64 KiB homebrew `.nds` ROM (ARM9 @ 0x8000, ARM7 @ 0xA000)
    let arm9_off: usize = 0x8000;
    let arm7_off: usize = 0xA000;
    let total_len: usize = 0x10000;
    let mut rom = vec![0u8; total_len];
    rom[0x000..0x00C].copy_from_slice(b"WMLT_BENCH97");
    rom[0x00C..0x010].copy_from_slice(b"WMLT");
    rom[0x010..0x012].copy_from_slice(b"00");
    rom[0x014] = 1; // 256 KiB nominal chip

    rom[0x020..0x024].copy_from_slice(&(arm9_off as u32).to_le_bytes());
    rom[0x024..0x028].copy_from_slice(&arm9_base.to_le_bytes());
    rom[0x028..0x02C].copy_from_slice(&arm9_base.to_le_bytes());
    rom[0x02C..0x030].copy_from_slice(&(arm9_code.len() as u32).to_le_bytes());

    rom[0x030..0x034].copy_from_slice(&(arm7_off as u32).to_le_bytes());
    rom[0x034..0x038].copy_from_slice(&arm7_base.to_le_bytes());
    rom[0x038..0x03C].copy_from_slice(&arm7_base.to_le_bytes());
    rom[0x03C..0x040].copy_from_slice(&(arm7_code.len() as u32).to_le_bytes());

    rom[0x080..0x084].copy_from_slice(&(total_len as u32).to_le_bytes());
    rom[0x084..0x088].copy_from_slice(&(NDS_HEADER_BYTES as u32).to_le_bytes());

    let crc = crc16_nds(0xFFFF, &rom[0x000..0x15E]);
    rom[0x15E..0x160].copy_from_slice(&crc.to_le_bytes());

    rom[arm9_off..arm9_off + arm9_code.len()].copy_from_slice(&arm9_code);
    rom[arm7_off..arm7_off + arm7_code.len()].copy_from_slice(&arm7_code);
    rom
}

/// Builds a clean-room synthetic ARM7TDMI `.gba` homebrew ROM used as a fallback by
/// `wasmulator bench --system gba` when no external `--media` ROM path is supplied.
///
/// Exercises real ARM7TDMI execution, Mode 3 `240×160` RGB555 framebuffer drawing,
/// VBlank IRQ handling via `0x0300_7FFC`, and `SWI 0x05` (`VBlankIntrWait`) pacing.
#[cfg(feature = "sys-gba")]
pub fn build_gba_bench_smoke_rom() -> Vec<u8> {
    let entry_addr = 0x0800_00C0u32;
    let mut rom = vec![0u8; 0x8000];

    // Branch at 0x0800_0000 -> entry at 0x0800_00C0 (diff = (0xC0 - 8) >> 2 = 0x2E)
    let entry_branch = 0xEA00_0000u32 | (((entry_addr - 0x0800_0008) >> 2) & 0x00FF_FFFF);
    rom[0..4].copy_from_slice(&entry_branch.to_le_bytes());

    // Valid 192-byte GBA cartridge header (`0xA0..0xC0`)
    rom[0xA0..0xAC].copy_from_slice(b"WMLT_GBABNCH");
    rom[0xAC..0xB0].copy_from_slice(b"WMLT");
    rom[0xB0..0xB2].copy_from_slice(b"00");
    rom[0xB2] = 0x96;
    let mut chk: u8 = 0;
    for &b in &rom[0xA0..0xBD] {
        chk = chk.wrapping_sub(b);
    }
    rom[0xBD] = chk.wrapping_sub(0x19);

    let mut asm = MiniArmAsm::new(entry_addr);
    // DISPCNT = Mode 3 | BG2 enable (`0x0403`)
    asm.ldr_lit(0, 0x0400_0000);
    asm.ldr_lit(1, 0x0403);
    asm.str16(1, 0, 0);
    // DISPSTAT = VBlank IRQ enable (`1 << 3`)
    asm.mov_imm(1, 1 << 3);
    asm.str16(1, 0, 4);
    // IE = VBlank (`1`), IME = 1
    asm.ldr_lit(0, 0x0400_0200);
    asm.mov_imm(1, 1);
    asm.str16(1, 0, 0);
    asm.str16(1, 0, 8);

    // Install minimal VBlank IRQ handler in IWRAM at 0x0300_7FFC:
    //   LDR R0, =0x04000202; MOV R1, #1; STRH R1, [R0];
    //   LDR R0, =0x03007FF8; STRH R1, [R0]; BX LR
    let irq_handler_addr = 0x0800_0400u32;
    asm.ldr_lit(0, 0x0300_7FFC);
    asm.ldr_lit(1, irq_handler_addr);
    asm.str32(1, 0, 0);

    // Fill initial Mode 3 strip in VRAM (`0x0600_0000`) with bright cyan (`0x7FE0`)
    asm.ldr_lit(4, 0x0600_0000);
    asm.ldr_lit(5, 0x7FE0_7FE0);
    asm.mov_imm(6, 120);
    let fill_loop = asm.pc();
    asm.str32(5, 4, 0);
    asm.add_imm(4, 4, 4);
    asm.emit(0xE256_6001); // SUBS R6, R6, #1
    asm.bne(fill_loop);

    // Per-frame loop: increment frame counter at EWRAM `0x0200_0000`, update a Mode 3 pixel,
    // do a small deterministic ALU loop, then wait on VBlank via `SWI 0x05` (`VBlankIntrWait`).
    let main_loop = asm.pc();
    asm.ldr_lit(6, 0x0200_0000);
    asm.ldr32(5, 6, 0);
    asm.add_imm(5, 5, 1);
    asm.str32(5, 6, 0);

    asm.ldr_lit(4, 0x0600_0000);
    asm.and_imm(1, 5, 0x1F);
    asm.ldr_lit(2, 0x03E0);
    asm.emit(0xE181_1002); // ORR R1, R1, R2
    asm.str16(1, 4, 0);

    asm.mov_imm(7, 128);
    let work_loop = asm.pc();
    asm.add_imm(8, 8, 1);
    asm.emit(0xE257_7001); // SUBS R7, R7, #1
    asm.bne(work_loop);

    asm.swi(0x05); // VBlankIntrWait
    asm.b(main_loop);

    let main_bytes = asm.finish();
    rom[0xC0..0xC0 + main_bytes.len()].copy_from_slice(&main_bytes);

    // IRQ handler at 0x0800_0400
    let mut irq = MiniArmAsm::new(irq_handler_addr);
    irq.ldr_lit(0, 0x0400_0202);
    irq.mov_imm(1, 1);
    irq.str16(1, 0, 0); // Ack IF VBlank
    irq.ldr_lit(0, 0x0300_7FF8);
    irq.str16(1, 0, 0); // Mark BIOS IntrCheckFlags VBlank
    irq.emit(0xE12F_FF1E); // BX LR
    let irq_bytes = irq.finish();
    rom[0x400..0x400 + irq_bytes.len()].copy_from_slice(&irq_bytes);

    rom
}

/// Parses a CLI `--gb-palette` preset slug (`classic-olive`, `pocket-gray`, `grayscale`)
/// or 4 comma-separated `#RRGGBB` triples into a 4-shade DMG RGB palette.
#[cfg(feature = "sys-gb")]
pub fn parse_gb_dmg_palette(raw: &str) -> Result<[[u8; 3]; 4], CliError> {
    let trimmed = raw.trim();
    if trimmed.eq_ignore_ascii_case("classic-olive")
        || trimmed.eq_ignore_ascii_case("classic_olive")
        || trimmed.eq_ignore_ascii_case("olive")
    {
        return Ok(DMG_PALETTE_CLASSIC_OLIVE);
    }
    if trimmed.eq_ignore_ascii_case("pocket-gray")
        || trimmed.eq_ignore_ascii_case("pocket_gray")
        || trimmed.eq_ignore_ascii_case("pocket")
    {
        return Ok(DMG_PALETTE_POCKET_GRAY);
    }
    if trimmed.eq_ignore_ascii_case("grayscale")
        || trimmed.eq_ignore_ascii_case("greyscale")
        || trimmed.eq_ignore_ascii_case("gray")
        || trimmed.eq_ignore_ascii_case("grey")
        || trimmed.eq_ignore_ascii_case("bw")
    {
        return Ok(DMG_PALETTE_GRAYSCALE);
    }

    let parts: Vec<&str> = trimmed.split(',').map(str::trim).collect();
    if parts.len() == 4 {
        let mut out = [[0u8; 3]; 4];
        for (i, part) in parts.iter().enumerate() {
            let hex = part.trim_start_matches('#');
            if hex.len() != 6 || !hex.chars().all(|c| c.is_ascii_hexdigit()) {
                return Err(CliError::InvalidArgument(format!(
                    "invalid custom GB palette color '{part}' (expected #RRGGBB)"
                )));
            }
            out[i] = [
                u8::from_str_radix(&hex[0..2], 16).unwrap(),
                u8::from_str_radix(&hex[2..4], 16).unwrap(),
                u8::from_str_radix(&hex[4..6], 16).unwrap(),
            ];
        }
        return Ok(out);
    }

    Err(CliError::InvalidArgument(format!(
        "unknown GB DMG palette '{raw}' (expected classic-olive, pocket-gray, grayscale, or 4 comma-separated #RRGGBB colors)"
    )))
}

/// Builds a clean-room synthetic 32 KiB SM83 `.gb`/`.gbc` smoke ROM used as a fallback by
/// `wasmulator bench --system gb` when no external `--media` ROM path is supplied.
///
/// Exercises real Sharp SM83 execution, DMG/CGB BG tilemap + OAM sprite rendering,
/// VBlank IRQ + `HALT` frame pacing, and per-frame `SCX` hardware scrolling.
#[cfg(feature = "sys-gb")]
pub fn build_gb_bench_smoke_rom() -> Vec<u8> {
    let mut rom = vec![0x00u8; 0x8000];

    // VBlank IRQ vector at $0040 -> RETI
    rom[0x0040] = 0xD9;

    // Entry point at $0100: NOP; JP $0150
    rom[0x0100] = 0x00;
    rom[0x0101] = 0xC3;
    rom[0x0102] = 0x50;
    rom[0x0103] = 0x01;

    // Header metadata ($0134..$014F): CGB-enhanced ROM-only 32 KiB
    rom[0x0134..0x0142].copy_from_slice(b"WMLT_GB_BENCH\0");
    rom[0x0143] = 0x80; // CGB-compatible (runs cleanly on both DMG and CGB)
    rom[0x0147] = 0x00; // ROM Only
    rom[0x0148] = 0x00; // 32 KiB
    rom[0x0149] = 0x00; // No RAM
    let mut chk = 0u8;
    for &b in &rom[0x0134..=0x014C] {
        chk = chk.wrapping_sub(b).wrapping_sub(1);
    }
    rom[0x014D] = chk;

    // CGB BG palette 0 data at $0200 (4 RGB555 colors)
    let cgb_pal: [u8; 8] = [0xFF, 0x7F, 0xE0, 0x3F, 0x80, 0x52, 0x00, 0x20];
    rom[0x0200..0x0208].copy_from_slice(&cgb_pal);

    #[rustfmt::skip]
    let code: &[u8] = &[
        // Wait for VBlank (LY >= 144) before disabling LCD
        0xF0, 0x44,       // LDH A, ($44) (LY)
        0xFE, 0x90,       // CP 144
        0x38, 0xFA,       // JR C, -6
        // Turn LCD off
        0xAF,             // XOR A
        0xE0, 0x40,       // LDH ($40 LCDC), A
        // DMG BGP & OBP0 palettes
        0x3E, 0xE4,       // LD A, $E4
        0xE0, 0x47,       // LDH ($47 BGP), A
        0xE0, 0x48,       // LDH ($48 OBP0), A
        // Upload 4-color CGB BG palette 0 via BCPS/BCPD
        0x3E, 0x80,       // LD A, $80 (auto-increment)
        0xE0, 0x68,       // LDH ($68 BCPS), A
        0x21, 0x00, 0x02, // LD HL, $0200
        0x06, 0x08,       // LD B, 8
        0x2A,             // LD A, (HL+)
        0xE0, 0x69,       // LDH ($69 BCPD), A
        0x05,             // DEC B
        0x20, 0xFA,       // JR NZ, -6
        // Write 16-byte checkerboard tile #1 at VRAM $8010
        0x21, 0x10, 0x80, // LD HL, $8010
        0x06, 0x08,       // LD B, 8
        0x3E, 0xF0,       // LD A, $F0
        0x22,             // LD (HL+), A
        0x3E, 0x0F,       // LD A, $0F
        0x22,             // LD (HL+), A
        0x05,             // DEC B
        0x20, 0xF7,       // JR NZ, -9
        // Populate 64 tilemap cells at $9800 with tile #1
        0x21, 0x00, 0x98, // LD HL, $9800
        0x06, 0x40,       // LD B, 64
        0x3E, 0x01,       // LD A, 1
        0x22,             // LD (HL+), A
        0x05,             // DEC B
        0x20, 0xFC,       // JR NZ, -4
        // Write OAM sprite #0 (Y=40, X=56, Tile=1, Attr=0) at $FE00
        0x21, 0x00, 0xFE, // LD HL, $FE00
        0x3E, 0x28, 0x22, // Y=40
        0x3E, 0x38, 0x22, // X=56
        0x3E, 0x01, 0x22, // Tile=1
        0xAF, 0x22,       // Attr=0
        // Turn LCD on (LCD on | $8000 tiledata | OBJ on | BG on)
        0x3E, 0x93,       // LD A, $93
        0xE0, 0x40,       // LDH ($40 LCDC), A
        // Enable VBlank IRQ
        0x3E, 0x01,       // LD A, 1
        0xE0, 0xFF,       // LDH ($FF IE), A
        0xFB,             // EI
        // Per-frame loop: HALT until VBlank, increment frame counter & SCX
        0x76,             // HALT
        0x00,             // NOP
        0x21, 0x00, 0xC0, // LD HL, $C000
        0x34,             // INC (HL)
        0x7E,             // LD A, (HL)
        0xE0, 0x43,       // LDH ($43 SCX), A
        0x18, 0xF5,       // JR -11
    ];
    rom[0x0150..0x0150 + code.len()].copy_from_slice(code);
    rom
}

/// Builds a clean-room synthetic 32 KiB HuC6280 `.pce` HuCard smoke ROM used as a fallback by
/// `wasmulator bench --system pce` when no external `--media` HuCard or CD disc is supplied.
///
/// Exercises HuC6280 7.16 MHz (`CSH`), MPR mapping, HuC6260 VCE 9-bit palette upload,
/// HuC6270 VDC BG tile + tilemap + VBlank IRQ scrolling (`BXR`), and HuC6280 6-ch PSG tone.
#[cfg(feature = "sys-pce")]
pub fn build_pce_bench_smoke_rom() -> Vec<u8> {
    let mut rom = vec![0xEAu8; 0x8000]; // 4 × 8 KiB banks (bank 0 mapped at $E000..$FFFF)
                                        // Reset vector at $FFFE -> $E000, IRQ1 (VDC VBlank) at $FFF8 -> $E200
    rom[0x1FFE..0x2000].copy_from_slice(&0xE000u16.to_le_bytes());
    rom[0x1FF8..0x1FFA].copy_from_slice(&0xE200u16.to_le_bytes());
    // Default RTI for IRQ2/TIQ/NMI at $E240
    for vec_off in [0x1FF6, 0x1FFA, 0x1FFC] {
        rom[vec_off..vec_off + 2].copy_from_slice(&0xE240u16.to_le_bytes());
    }
    rom[0x0240] = 0x40; // RTI

    #[rustfmt::skip]
    let reset_code: &[u8] = &[
        0x78,                   // SEI
        0xD4,                   // CSH (7.16 MHz high-speed mode)
        0xA9, 0xFF, 0x53, 0x01, // TAM #$01 (MPR0 = $FF hardware I/O)
        0xA9, 0xF8, 0x53, 0x02, // TAM #$02 (MPR1 = $F8 8 KiB Work RAM at $2000)
        0xA2, 0xFF, 0x9A,       // LDX #$FF; TXS
        // VCE: 5.37 MHz (256px), upload 4 colors to CRAM index 0..3
        0x03, 0x00,             // ST0 #0 (VDC MAWR)
        0x9C, 0x00, 0x04,       // STZ VCE CR ($0400)
        0x9C, 0x02, 0x04,       // STZ VCE CTA lo
        0x9C, 0x03, 0x04,       // STZ VCE CTA hi
        // Color 0: dark blue (GRB 0,0,3 -> 0x0003)
        0xA9, 0x03, 0x8D, 0x04, 0x04, 0x9C, 0x05, 0x04,
        // Color 1: bright green (GRB 7,0,0 -> 0x01C0)
        0xA9, 0xC0, 0x8D, 0x04, 0x04, 0xA9, 0x01, 0x8D, 0x05, 0x04,
        // Color 2: orange/gold (GRB 5,7,1 -> 0x0179)
        0xA9, 0x79, 0x8D, 0x04, 0x04, 0xA9, 0x01, 0x8D, 0x05, 0x04,
        // Color 3: white (GRB 7,7,7 -> 0x01FF)
        0xA9, 0xFF, 0x8D, 0x04, 0x04, 0xA9, 0x01, 0x8D, 0x05, 0x04,
        // VDC MWR = 32x32 tilemap ($0000), MAWR = $1000 (tile #256 at $1000..$100F)
        0x03, 0x09, 0x13, 0x00, 0x23, 0x00, // ST0 #9; ST1 #0; ST2 #0
        0x03, 0x00, 0x13, 0x00, 0x23, 0x10, // ST0 #0; ST1 #$00; ST2 #$10 (MAWR=$1000)
        0x03, 0x02,                         // ST0 #2 (VWR)
        // Write 16-word (32-byte) 4bpp checkerboard tile at VRAM $1000
        0xA2, 0x08,                         // LDX #8
        0x13, 0xF0, 0x23, 0x0F,             // plane 0/1 row
        0xCA, 0xD0, 0xFA,                   // DEX; BNE -6
        0xA2, 0x08,                         // LDX #8
        0x13, 0xAA, 0x23, 0x55,             // plane 2/3 row
        0xCA, 0xD0, 0xFA,                   // DEX; BNE -6
        // Fill first 256 BAT entries at VRAM $0000 with tile #$0100 (palette 0)
        0x03, 0x00, 0x13, 0x00, 0x23, 0x00, // MAWR = $0000
        0x03, 0x02,                         // VWR
        0xA2, 0x00,                         // LDX #0 (256 iterations)
        0x13, 0x00, 0x23, 0x01,             // BAT word = $0100
        0xCA, 0xD0, 0xFA,                   // DEX; BNE -6
        // Configure HuC6280 PSG channel 0 subtle wavetable tone
        0x9C, 0x00, 0x08,                   // PSG select ch 0
        0xA9, 0xFF, 0x8D, 0x01, 0x08,       // PSG main balance = max L/R
        0xA9, 0x70, 0x8D, 0x02, 0x08,       // freq lo
        0xA9, 0x01, 0x8D, 0x03, 0x08,       // freq hi
        0xA9, 0xFF, 0x8D, 0x05, 0x08,       // ch balance
        0xA2, 0x10,                         // 16 high + 16 low square samples
        0xA9, 0x18, 0x8D, 0x06, 0x08, 0xCA, 0xD0, 0xF8,
        0xA2, 0x10,
        0xA9, 0x08, 0x8D, 0x06, 0x08, 0xCA, 0xD0, 0xF8,
        0xA9, 0x90, 0x8D, 0x04, 0x08,       // ch0 on, vol = 16
        // Enable VDC BG + VBlank IRQ (CR = $0088) and unmask IRQ1 ($1402 = $00)
        0x03, 0x05, 0x13, 0x88, 0x23, 0x00, // VDC CR = BG_ENABLE | VBLANK_IRQ
        0x9C, 0x02, 0x14,                   // IRQ disable mask = 0
        0x9C, 0x10, 0x20,                   // STZ $2010 (frame counter)
        0x58,                               // CLI
        // Idle wait loop
        0xEA,                               // NOP
        0x80, 0xFD,                         // BRA -3
    ];
    rom[0x0000..reset_code.len()].copy_from_slice(reset_code);

    // IRQ1 (VDC VBlank) handler at $E200: ack VDC status, bump $2010, scroll BXR
    #[rustfmt::skip]
    let irq1_code: &[u8] = &[
        0x48,                   // PHA
        0xAD, 0x00, 0x00,       // LDA $0000 (ack VDC status)
        0xEE, 0x10, 0x20,       // INC $2010
        0x03, 0x07,             // ST0 #7 (BXR)
        0xAD, 0x10, 0x20,       // LDA $2010
        0x8D, 0x02, 0x00,       // STA VDC data lo
        0x9C, 0x03, 0x00,       // STZ VDC data hi
        0x68,                   // PLA
        0x40,                   // RTI
    ];
    rom[0x0200..0x0200 + irq1_code.len()].copy_from_slice(irq1_code);
    rom
}

/// Builds a clean-room Anex86 1.25 MB 2HD `.fdi` synthetic smoke disk used as a fallback by
/// `wasmulator bench --system pc98` when no external `--media`/`--rom` path is supplied.
///
/// IPL-boots at `1FC0:0000`, configures 16-color analog palette + GRCG TDW fill across 4-plane
/// GVRAM + TVRAM banner, unmasks VSync IRQ2, and runs a clean `STI; HLT` frame-sync loop.
#[cfg(feature = "sys-pc98")]
pub fn build_pc98_bench_smoke_fdi() -> Vec<u8> {
    const HDR_SIZE: usize = 4096;
    const FDD_DATA_SIZE: usize = 77 * 2 * 8 * 1024; // 1,261,568 B
    let mut img = vec![0u8; HDR_SIZE + FDD_DATA_SIZE];

    // Anex86 4096-byte header (LE u32 at 0x00..0x20)
    let hdr_fields: [u32; 8] = [
        0,                    // dummy
        0x90,                 // fddtype (1.25 MB 2HD)
        HDR_SIZE as u32,      // headersize
        FDD_DATA_SIZE as u32, // fddsize
        1024,                 // sectorsize
        8,                    // sectors
        2,                    // surfaces
        77,                   // cylinders
    ];
    for (i, &v) in hdr_fields.iter().enumerate() {
        img[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
    }

    // Position-independent 16-bit x86 IPL at C=0/H=0/R=1 (loaded at 1FC0:0000)
    #[rustfmt::skip]
    let ipl: &[u8] = &[
        0xEB, 0x06, 0x90, 0x90, b'I', b'P', b'L', b'1', // JMP +6; NOP; NOP; "IPL1"
        0xFA, 0xFC,                                     // CLI; CLD
        0xB8, 0x00, 0x0A, 0xCD, 0x18,                   // MOV AX, 0x0A00; INT 18h (80x25)
        0xB4, 0x0C, 0xCD, 0x18,                         // MOV AH, 0x0C; INT 18h (Text ON)
        0xB4, 0x40, 0xCD, 0x18,                         // MOV AH, 0x40; INT 18h (Gfx ON)
        0xB0, 0x01, 0xE6, 0x6A,                         // 16-color analog palette
        0xB0, 0x05, 0xE6, 0xA8,                         // Palette idx 5
        0xB0, 0x0E, 0xE6, 0xAA,                         // G = 14
        0xB0, 0x02, 0xE6, 0xAC,                         // R = 2
        0xB0, 0x0F, 0xE6, 0xAE,                         // B = 15
        // GRCG TDW fill Color 5 (B=FF, R=00, G=FF, E=00) across top 200 scanlines of GVRAM
        0xB0, 0x80, 0xE6, 0x7C,
        0xB0, 0xFF, 0xE6, 0x7E,
        0xB0, 0x00, 0xE6, 0x7E,
        0xB0, 0xFF, 0xE6, 0x7E,
        0xB0, 0x00, 0xE6, 0x7E,
        0xB8, 0x00, 0xA8, 0x8E, 0xC0,                   // MOV AX, 0xA800; MOV ES, AX
        0x31, 0xFF,                                     // XOR DI, DI
        0xB9, 0x80, 0x3E,                               // MOV CX, 16000 (200 * 80)
        0xF3, 0xAA,                                     // REP STOSB
        0xB0, 0x00, 0xE6, 0x7C,                         // Disable GRCG
        // Write "PC98" banner to TVRAM ($A0000) & visible white attrs ($A2000)
        0xB8, 0x00, 0xA0, 0x8E, 0xC0,
        0x26, 0xC7, 0x06, 0x00, 0x00, b'P', 0x00,
        0x26, 0xC7, 0x06, 0x02, 0x00, b'C', 0x00,
        0x26, 0xC7, 0x06, 0x04, 0x00, b'9', 0x00,
        0x26, 0xC7, 0x06, 0x06, 0x00, b'8', 0x00,
        0xB8, 0x00, 0xA2, 0x8E, 0xC0,
        0x26, 0xC7, 0x06, 0x00, 0x00, 0xE1, 0x00,
        0x26, 0xC7, 0x06, 0x02, 0x00, 0xE1, 0x00,
        0x26, 0xC7, 0x06, 0x04, 0x00, 0xE1, 0x00,
        0x26, 0xC7, 0x06, 0x06, 0x00, 0xE1, 0x00,
        // Unmask VSync IRQ2 and enter clean HLT loop
        0xB0, 0xFB, 0xE6, 0x02,
        0xB0, 0x00, 0xE6, 0x64,
        0xFB, 0xF4, 0xE6, 0x64, 0xEB, 0xFA,             // STI; HLT; OUT 0x64, AL; JMP -6
    ];
    img[HDR_SIZE..HDR_SIZE + ipl.len()].copy_from_slice(ipl);
    img
}

#[cfg(test)]
mod tests {
    use super::*;
    use wasmulator_core_api::CheatKind;

    #[test]
    fn parse_cheat_specs_supports_raw_and_game_genie() {
        let engine =
            parse_cheat_specs(SystemId::Nes, &[String::from("075A:8:09,GOSSIP;0010:FF")]).unwrap();
        assert_eq!(engine.table().entries().len(), 3);
        assert!(matches!(
            engine.table().entries()[0].kind,
            CheatKind::RamWrite {
                addr: 0x075A,
                value: 0x09,
                ..
            }
        ));
        assert!(matches!(
            engine.table().entries()[1].kind,
            CheatKind::RomCompareReplace {
                addr: 0xD1DD,
                value: 0x14,
                ..
            }
        ));
    }

    #[test]
    fn parse_cheat_specs_supports_snes_raw_par_and_game_genie() {
        let engine = parse_cheat_specs(
            SystemId::Snes,
            &[String::from(
                "0010:8:77,0DBE63,7E0DBE:63,7E1234AB,3C6D-4DDD",
            )],
        )
        .unwrap();
        let entries = engine.table().entries();
        assert_eq!(entries.len(), 5);
        assert!(matches!(
            entries[0].kind,
            CheatKind::RamWrite {
                region_id: 0,
                addr: 0x0010,
                value: 0x77,
                ..
            }
        ));
        // 6-hex PAR shorthand `0DBE63` expands to `$7E:0DBE = $63`
        assert!(matches!(
            entries[1].kind,
            CheatKind::RamWrite {
                region_id: 0,
                addr: 0x7E_0DBE,
                value: 0x63,
                ..
            }
        ));
        // `7E0DBE:63`
        assert!(matches!(
            entries[2].kind,
            CheatKind::RamWrite {
                region_id: 0,
                addr: 0x7E_0DBE,
                value: 0x63,
                ..
            }
        ));
        // 8-hex PAR `7E1234AB`
        assert!(matches!(
            entries[3].kind,
            CheatKind::RamWrite {
                region_id: 0,
                addr: 0x7E_1234,
                value: 0xAB,
                ..
            }
        ));
        // SNES Game Genie `3C6D-4DDD` -> `$80:8000 = 0xEA`
        assert!(matches!(
            entries[4].kind,
            CheatKind::RomCompareReplace {
                addr: 0x80_8000,
                value: 0xEA,
                compare: None,
            }
        ));
    }

    #[test]
    fn file_block_storage_read_write_flush_and_bounds() {
        let tmp =
            std::env::temp_dir().join(format!("wasmulator-fbs-test-{}.bin", std::process::id()));
        fs::write(&tmp, [1u8, 2, 3, 4, 5, 6, 7, 8]).unwrap();

        let mut ro = FileBlockStorage::open_read_only(&tmp).unwrap();
        assert_eq!(ro.len(), 8);
        assert!(!ro.is_writable());
        let mut buf = [0u8; 4];
        assert_eq!(ro.read_at(2, &mut buf).unwrap(), 4);
        assert_eq!(buf, [3, 4, 5, 6]);
        assert_eq!(ro.write_at(0, &[9]), Err(StorageError::ReadOnly));

        let mut rw = FileBlockStorage::open_read_write(&tmp).unwrap();
        assert!(rw.is_writable());
        assert_eq!(rw.write_at(4, &[0xAA, 0xBB]).unwrap(), 2);
        assert!(rw.is_dirty());
        rw.flush().unwrap();
        assert!(!rw.is_dirty());
        let mut verify = [0u8; 2];
        rw.read_exact_at(4, &mut verify).unwrap();
        assert_eq!(verify, [0xAA, 0xBB]);
        assert!(matches!(
            rw.read_exact_at(7, &mut verify),
            Err(StorageError::OutOfBounds { .. })
        ));

        let _ = fs::remove_file(&tmp);
    }

    #[test]
    fn growable_file_block_storage_creates_lazily_and_persists() {
        let tmp = std::env::temp_dir().join(format!(
            "wasmulator-growable-srm-{}.srm",
            std::process::id()
        ));
        let _ = fs::remove_file(&tmp);

        let mut store = GrowableFileBlockStorage::open_or_create(&tmp).unwrap();
        assert_eq!(store.len(), 0);
        assert!(store.read_all().unwrap().is_empty());
        assert!(!tmp.exists(), "lazy create must not create empty file yet");

        store.write_at(0, &[0x11, 0x22, 0x33, 0x44]).unwrap();
        assert!(store.is_dirty());
        assert_eq!(store.len(), 4);
        store.flush().unwrap();
        assert!(!store.is_dirty());
        assert_eq!(fs::read(&tmp).unwrap(), vec![0x11, 0x22, 0x33, 0x44]);

        let mut reopened = GrowableFileBlockStorage::open_or_create(&tmp).unwrap();
        assert_eq!(reopened.read_all().unwrap(), vec![0x11, 0x22, 0x33, 0x44]);
        let _ = fs::remove_file(&tmp);
    }

    #[cfg(feature = "sys-snes")]
    #[test]
    fn snes_factory_options_and_validation() {
        let factory = DefaultMachineFactory;
        let mut cfg = MachineLaunchConfig::new(SystemId::Snes, None);
        cfg.region = Some(String::from("pal"));
        cfg.snes_pseudo_hires = true;
        cfg.snes_deinterlace = Some(String::from("bob"));
        cfg.snes_mouse_port = Some(1);
        let machine = factory.create(&cfg).unwrap();
        assert_eq!(machine.descriptor().id, SystemId::Snes);
        let snes = machine.as_any().downcast_ref::<SnesMachine>().unwrap();
        assert_eq!(snes.config().region, SnesRegion::Pal);
        assert!(!snes.config().auto_region);
        assert!(snes.config().video.pseudo_hires_blend);
        assert_eq!(snes.config().video.deinterlace, SnesDeinterlaceMode::Bob);
        assert_eq!(snes.config().mouse_port, Some(1));

        // `-1` maps to automatic mouse port (`None`)
        let mut auto_cfg = MachineLaunchConfig::new(SystemId::Snes, None);
        auto_cfg.snes_mouse_port = Some(-1);
        let auto_m = factory.create(&auto_cfg).unwrap();
        let auto_snes = auto_m.as_any().downcast_ref::<SnesMachine>().unwrap();
        assert!(auto_snes.config().auto_region);
        assert_eq!(auto_snes.config().mouse_port, None);

        // Invalid region, deinterlace, and mouse port rejected cleanly
        let mut bad = MachineLaunchConfig::new(SystemId::Snes, None);
        bad.region = Some(String::from("secam"));
        assert!(matches!(
            factory.create(&bad),
            Err(CliError::InvalidArgument(_))
        ));
        bad.region = None;
        bad.snes_deinterlace = Some(String::from("blend"));
        assert!(matches!(
            factory.create(&bad),
            Err(CliError::InvalidArgument(_))
        ));
        bad.snes_deinterlace = None;
        bad.snes_mouse_port = Some(2);
        assert!(matches!(
            factory.create(&bad),
            Err(CliError::InvalidArgument(_))
        ));

        // Smoke ROM loads cleanly into SnesMachine
        let mut smoke = SnesMachine::new();
        smoke.load_rom_bytes(&build_snes_bench_smoke_rom()).unwrap();
    }

    #[cfg(feature = "sys-msx")]
    #[test]
    fn msx_factory_profiles_regions_and_extension_routing() {
        let factory = DefaultMachineFactory;
        for profile in ["msx1", "msx2", "msx2plus", "korean-msx2", "korean-msx2plus"] {
            for region in ["ntsc", "pal"] {
                let mut cfg = MachineLaunchConfig::new(SystemId::Msx, None);
                cfg.profile = Some(profile.to_string());
                cfg.region = Some(region.to_string());
                let machine = factory.create(&cfg).unwrap();
                assert_eq!(machine.descriptor().id, SystemId::Msx);
            }
        }

        // Unknown MSX profile and region return crisp InvalidArgument errors.
        let mut bad = MachineLaunchConfig::new(SystemId::Msx, None);
        bad.profile = Some(String::from("msx99"));
        assert!(matches!(
            factory.create(&bad),
            Err(CliError::InvalidArgument(_))
        ));
        bad.profile = Some(String::from("msx2"));
        bad.region = Some(String::from("secam"));
        assert!(matches!(
            factory.create(&bad),
            Err(CliError::InvalidArgument(_))
        ));

        // MSX primary `--media` extension routing
        assert_eq!(
            resolve_primary_media_slot(SystemId::Msx, Path::new("disk.dsk")),
            msx_media_slots::FLOPPY_A
        );
        assert_eq!(
            resolve_primary_media_slot(SystemId::Msx, Path::new("TAPE.CAS")),
            msx_media_slots::CASSETTE
        );
        assert_eq!(
            resolve_primary_media_slot(SystemId::Msx, Path::new("game.rom")),
            msx_media_slots::CART_A
        );
        assert_eq!(
            resolve_primary_media_slot(SystemId::Msx, Path::new("game.mx2")),
            msx_media_slots::CART_A
        );
        assert_eq!(
            resolve_primary_media_slot(SystemId::Snes, Path::new("game.sfc")),
            snes_media_slots::CARTRIDGE
        );
        assert_eq!(
            resolve_primary_media_slot(SystemId::Snes, Path::new("game.smc")),
            snes_media_slots::CARTRIDGE
        );
        assert_eq!(
            resolve_primary_media_slot(SystemId::Snes, Path::new("game.fig")),
            snes_media_slots::CARTRIDGE
        );
        assert_eq!(
            resolve_primary_media_slot(SystemId::Snes, Path::new("GAME.FIG")),
            snes_media_slots::CARTRIDGE
        );
        assert_eq!(
            resolve_primary_media_slot(SystemId::Snes, Path::new("game.swc")),
            snes_media_slots::CARTRIDGE
        );
        assert_eq!(
            resolve_primary_media_slot(SystemId::Snes, Path::new("GAME.SWC")),
            snes_media_slots::CARTRIDGE
        );
        assert_eq!(
            resolve_primary_media_slot(SystemId::Snes, Path::new("save.srm")),
            snes_media_slots::BATTERY_SRAM
        );
        assert_eq!(
            resolve_primary_media_slot(SystemId::Nes, Path::new("disk.dsk")),
            0
        );
    }

    #[cfg(feature = "sys-msx")]
    #[test]
    fn msx_factory_mapper_override_and_expansion_audio_flags() {
        let factory = DefaultMachineFactory;

        // Valid mapper slugs parse cleanly; invalid slug lists valid slugs.
        assert_eq!(parse_msx_mapper("plain").unwrap(), MapperKind::Plain);
        assert_eq!(
            parse_msx_mapper("konamiscc").unwrap(),
            MapperKind::KonamiScc
        );
        assert_eq!(parse_msx_mapper("ASCII8").unwrap(), MapperKind::Ascii8);
        assert_eq!(parse_msx_mapper("gm2").unwrap(), MapperKind::GameMaster2);
        let err = parse_msx_mapper("not-a-mapper").unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("plain"));
        assert!(msg.contains("ascii8"));
        assert!(msg.contains("gamemaster2"));

        // `--msx-audio` and `--moonsound` wire directly into MsxConfig and MsxAudioMixer.
        let mut cfg = MachineLaunchConfig::new(SystemId::Msx, None);
        cfg.msx_audio = true;
        cfg.moonsound = true;
        let machine = factory.create(&cfg).unwrap();
        let msx = machine.as_any().downcast_ref::<MsxMachine>().unwrap();
        assert!(msx.config().enable_msx_audio);
        assert!(msx.config().enable_moonsound);
        assert!(msx.bus().audio.y8950_enabled());
        assert!(msx.bus().audio.opl4_enabled());

        // Default flags leave both expansion audio chips disabled.
        let default_cfg = MachineLaunchConfig::new(SystemId::Msx, None);
        let default_machine = factory.create(&default_cfg).unwrap();
        let default_msx = default_machine
            .as_any()
            .downcast_ref::<MsxMachine>()
            .unwrap();
        assert!(!default_msx.config().enable_msx_audio);
        assert!(!default_msx.config().enable_moonsound);

        // `--mapper` overrides MegaROM auto-detection via `MsxMachine::load_rom_bytes`.
        let tmp = std::env::temp_dir().join(format!(
            "wasmulator-mapper-override-{}.rom",
            std::process::id()
        ));
        let mut rom = vec![0u8; 64 * 1024];
        rom[0] = b'A';
        rom[1] = b'B';
        fs::write(&tmp, &rom).unwrap();

        let mut ov_cfg = MachineLaunchConfig::new(SystemId::Msx, Some(tmp.clone()));
        ov_cfg.mapper = Some(String::from("ascii8"));
        let mut ov_machine = factory.create(&ov_cfg).unwrap();
        mount_launch_assets(&mut *ov_machine, &ov_cfg).unwrap();
        let ov_msx = ov_machine.as_any().downcast_ref::<MsxMachine>().unwrap();
        assert_eq!(
            ov_msx.bus().slots.cartridge_a().unwrap().mapper(),
            MapperKind::Ascii8
        );

        // Invalid mapper slug rejected cleanly.
        let mut bad_mapper = MachineLaunchConfig::new(SystemId::Msx, Some(tmp.clone()));
        bad_mapper.mapper = Some(String::from("bogus"));
        assert!(matches!(
            factory.create(&bad_mapper),
            Err(CliError::InvalidArgument(_))
        ));

        // `--mapper` on non-MSX rejected cleanly.
        let mut nes_mapper = MachineLaunchConfig::new(SystemId::Nes, None);
        nes_mapper.mapper = Some(String::from("ascii8"));
        assert!(matches!(
            factory.create(&nes_mapper),
            Err(CliError::InvalidArgument(_))
        ));

        let _ = fs::remove_file(&tmp);
    }

    #[cfg(feature = "sys-nds")]
    #[test]
    fn nds_factory_options_cheats_firmware_and_smoke_rom() {
        let factory = DefaultMachineFactory;
        let mut cfg = MachineLaunchConfig::new(SystemId::Nds, None);
        cfg.nds_3d_scale = Some(3);
        cfg.nds_lcd_correction = true;
        let machine = factory.create(&cfg).unwrap();
        assert_eq!(machine.descriptor().id, SystemId::Nds);
        let nds = machine.as_any().downcast_ref::<NdsMachine>().unwrap();
        assert_eq!(nds.config().clamped_3d_scale(), 3);
        assert!(nds.config().lcd_color_correction);

        // Invalid 3D scale rejected cleanly
        let mut bad = MachineLaunchConfig::new(SystemId::Nds, None);
        bad.nds_3d_scale = Some(5);
        assert!(matches!(
            factory.create(&bad),
            Err(CliError::InvalidArgument(_))
        ));

        // Firmware slot normalization
        assert_eq!(
            normalize_firmware_slot_id(SystemId::Nds, "bios7", Path::new("bios7.bin")),
            nds_firmware_ids::BIOS7
        );
        assert_eq!(
            normalize_firmware_slot_id(SystemId::Nds, "bios", Path::new("my_arm9.bin")),
            nds_firmware_ids::BIOS9
        );
        assert_eq!(
            normalize_firmware_slot_id(SystemId::Nds, "firmware", Path::new("fw.bin")),
            nds_firmware_ids::FIRMWARE
        );

        // Media slot routing
        assert_eq!(
            resolve_primary_media_slot(SystemId::Nds, Path::new("game.nds")),
            nds_media_slots::GAME_CARD
        );
        assert_eq!(
            resolve_primary_media_slot(SystemId::Nds, Path::new("game.srl")),
            nds_media_slots::GAME_CARD
        );
        assert_eq!(
            resolve_primary_media_slot(SystemId::Nds, Path::new("game.ids")),
            nds_media_slots::GAME_CARD
        );
        assert_eq!(
            resolve_primary_media_slot(SystemId::Nds, Path::new("game.sav")),
            nds_media_slots::SAVE_BACKUP
        );
        assert_eq!(
            resolve_primary_media_slot(SystemId::Nds, Path::new("game.dsv")),
            nds_media_slots::SAVE_BACKUP
        );

        // ARDS (single + multi-line with offset/conditional) + Raw cheats
        let engine = parse_cheat_specs(
            SystemId::Nds,
            &[String::from(
                "02100300 1337C0DE, D3000000 02000000; 10100304 0000BEEF; D2000000 00000000, 00100308:8:5A",
            )],
        )
        .unwrap();
        assert_eq!(engine.table().entries().len(), 3);
        assert!(matches!(
            engine.table().entries()[0].kind,
            CheatKind::RamWrite {
                addr: 0x0210_0300,
                value: 0x1337_C0DE,
                ..
            }
        ));
        assert!(matches!(
            engine.table().entries()[1].kind,
            CheatKind::RamWrite {
                addr: 0x0210_0304,
                value: 0xBEEF,
                ..
            }
        ));
        assert!(matches!(
            engine.table().entries()[2].kind,
            CheatKind::RamWrite {
                addr: 0x0010_0308,
                value: 0x5A,
                ..
            }
        ));

        // Synthetic bench smoke ROM boots cleanly in NdsMachine
        let mut smoke = NdsMachine::new();
        smoke.load_rom_bytes(build_nds_bench_smoke_rom()).unwrap();
    }

    #[cfg(feature = "sys-psp")]
    #[test]
    fn psp_factory_options_cheats_firmware_and_routing() {
        let factory = DefaultMachineFactory;
        let mut cfg = MachineLaunchConfig::new(SystemId::Psp, None);
        cfg.psp_3d_scale = Some(3);
        cfg.psp_wasm_jit = true;
        cfg.psp_lcd_correction = true;
        let machine = factory.create(&cfg).unwrap();
        assert_eq!(machine.descriptor().id, SystemId::Psp);
        let psp = machine.as_any().downcast_ref::<PspMachine>().unwrap();
        assert_eq!(psp.config().clamped_3d_scale(), 3);
        assert!(psp.config().software_3d_enabled);
        assert!(psp.config().use_wasm_jit);
        assert!(psp.config().headless_utility_auto_confirm);
        assert!(psp.config().lcd_color_correction);

        #[cfg(feature = "native-jit")]
        {
            let mut jit_cfg = MachineLaunchConfig::new(SystemId::Psp, None);
            jit_cfg.native_jit = true;
            let jit_machine = factory.create(&jit_cfg).unwrap();
            let psp_jit = jit_machine.as_any().downcast_ref::<PspMachine>().unwrap();
            assert!(psp_jit.native_jit_enabled());
            assert!(!psp_jit.config().use_wasm_jit);

            // Conflict between --native-jit and --psp-wasm-jit rejected cleanly
            jit_cfg.psp_wasm_jit = true;
            assert!(factory.create(&jit_cfg).is_err());
        }

        // Invalid 3D scale rejected cleanly
        let mut bad = MachineLaunchConfig::new(SystemId::Psp, None);
        bad.psp_3d_scale = Some(5);
        assert!(matches!(
            factory.create(&bad),
            Err(CliError::InvalidArgument(_))
        ));

        // Firmware slot normalization
        assert_eq!(
            normalize_firmware_slot_id(SystemId::Psp, "psp-font", Path::new("open.pgf")),
            psp_firmware_ids::FONT
        );
        assert_eq!(
            normalize_firmware_slot_id(SystemId::Psp, "font", Path::new("open.pgf")),
            psp_firmware_ids::FONT
        );
        assert_eq!(
            normalize_firmware_slot_id(SystemId::Psp, "bios", Path::new("open.pgf")),
            psp_firmware_ids::FONT
        );

        // Media slot routing
        for sample in ["game.iso", "game.cso", "EBOOT.PBP", "smoke.elf", "mod.prx"] {
            assert_eq!(
                resolve_primary_media_slot(SystemId::Psp, Path::new(sample)),
                psp_media_slots::UMD_DISC
            );
        }
        for save in ["stick.sav", "stick.img", "stick.ms0"] {
            assert_eq!(
                resolve_primary_media_slot(SystemId::Psp, Path::new(save)),
                psp_media_slots::MEMORY_STICK
            );
        }

        // CWCheat (static + multi-line pointer) + Raw cheats
        let engine = parse_cheat_specs(
            SystemId::Psp,
            &[String::from(
                "_L 0x20150000 0x0000270F, _L 0x60150010 0x0000BEEF; _L 0x00010001 0x00000010, 08950020:16:CAFE",
            )],
        )
        .unwrap();
        assert_eq!(engine.table().entries().len(), 3);
        assert!(matches!(
            engine.table().entries()[0].kind,
            CheatKind::RamWrite {
                addr: 0x0895_0000,
                value: 0x0000_270F,
                ..
            }
        ));
        assert!(matches!(
            engine.table().entries()[2].kind,
            CheatKind::RamWrite {
                addr: 0x0895_0020,
                value: 0xCAFE,
                ..
            }
        ));
    }

    #[cfg(feature = "sys-gba")]
    #[test]
    fn gba_factory_options_cheats_firmware_and_smoke_rom() {
        let factory = DefaultMachineFactory;
        let mut cfg = MachineLaunchConfig::new(SystemId::Gba, None);
        cfg.gba_lcd_color_correction = true;
        let machine = factory.create(&cfg).unwrap();
        assert_eq!(machine.descriptor().id, SystemId::Gba);
        let gba = machine.as_any().downcast_ref::<GbaMachine>().unwrap();
        assert!(gba.video_options().lcd_color_correction);

        // Firmware slot normalization
        assert_eq!(
            normalize_firmware_slot_id(SystemId::Gba, "gba-bios", Path::new("gba_bios.bin")),
            gba_firmware_ids::BIOS
        );
        assert_eq!(
            normalize_firmware_slot_id(SystemId::Gba, "bios", Path::new("bios.bin")),
            gba_firmware_ids::BIOS
        );

        // Media slot routing
        assert_eq!(
            resolve_primary_media_slot(SystemId::Gba, Path::new("arm.gba")),
            gba_media_slots::CARTRIDGE
        );
        assert_eq!(
            resolve_primary_media_slot(SystemId::Gba, Path::new("save.sav")),
            gba_media_slots::SAVE
        );

        // Multi-line GBA GameShark/AR + Raw cheats
        let engine = parse_cheat_specs(
            SystemId::Gba,
            &[String::from(
                "02000100 0000005A, 42000200 00000010; 00020002 00000001, 02000300:16:1234",
            )],
        )
        .unwrap();
        assert_eq!(engine.table().entries().len(), 4);

        // Synthetic bench smoke ROM loads cleanly in GbaMachine
        let mut smoke = GbaMachine::new();
        smoke.load_rom_bytes(build_gba_bench_smoke_rom()).unwrap();
        assert!(smoke.bus().cart.as_ref().unwrap().header().complement_valid);
    }

    #[cfg(feature = "sys-gb")]
    #[test]
    fn gb_factory_options_cheats_firmware_and_smoke_rom() {
        let factory = DefaultMachineFactory;
        let mut cfg = MachineLaunchConfig::new(SystemId::Gb, None);
        cfg.profile = Some(String::from("cgb"));
        cfg.gb_palette = Some(String::from("grayscale"));
        cfg.gb_color_correction = Some(false);
        let machine = factory.create(&cfg).unwrap();
        assert_eq!(machine.descriptor().id, SystemId::Gb);
        let gb = machine.as_any().downcast_ref::<GbMachine>().unwrap();
        assert_eq!(gb.config().profile, GbHardwareProfile::Cgb);
        assert_eq!(gb.config().dmg_palette, DMG_PALETTE_GRAYSCALE);
        assert!(!gb.config().color_correction);

        // Custom 4-color hex palette parses cleanly
        let custom = parse_gb_dmg_palette("#FFFFFF,#AAAAAA,#555555,#000000").unwrap();
        assert_eq!(custom, DMG_PALETTE_GRAYSCALE);
        assert!(parse_gb_dmg_palette("bogus-palette").is_err());

        // Unknown profile rejected cleanly
        let mut bad = MachineLaunchConfig::new(SystemId::Gb, None);
        bad.profile = Some(String::from("sgb99"));
        assert!(matches!(
            factory.create(&bad),
            Err(CliError::InvalidArgument(_))
        ));

        // Firmware slot normalization
        assert_eq!(
            normalize_firmware_slot_id(SystemId::Gb, "gb-boot", Path::new("dmg_boot.bin")),
            gb_firmware_ids::GB_BOOT
        );
        assert_eq!(
            normalize_firmware_slot_id(SystemId::Gb, "gbc-boot", Path::new("cgb_boot.bin")),
            gb_firmware_ids::GBC_BOOT
        );
        assert_eq!(
            normalize_firmware_slot_id(SystemId::Gb, "bios", Path::new("my_cgb_boot.bin")),
            gb_firmware_ids::GBC_BOOT
        );

        // Media slot routing
        assert_eq!(
            resolve_primary_media_slot(SystemId::Gb, Path::new("game.gb")),
            gb_media_slots::CARTRIDGE
        );
        assert_eq!(
            resolve_primary_media_slot(SystemId::Gb, Path::new("game.gbc")),
            gb_media_slots::CARTRIDGE
        );
        assert_eq!(
            resolve_primary_media_slot(SystemId::Gb, Path::new("save.sav")),
            gb_media_slots::SAVE_RAM
        );
        assert_eq!(
            resolve_primary_media_slot(SystemId::Gb, Path::new("clock.rtc")),
            gb_media_slots::SAVE_RAM
        );

        // GB Game Genie (6/9-char), GameShark (WRAM/CGB-WRAM/SRAM), and Raw cheats
        let engine = parse_cheat_specs(
            SystemId::Gb,
            &[String::from(
                "004-BCE,004-BCE-E66;016310C0,92AB20D1,819905A0,C020:8:55",
            )],
        )
        .unwrap();
        assert_eq!(engine.table().entries().len(), 6);

        // Synthetic bench smoke ROM loads cleanly in GbMachine
        let mut smoke = GbMachine::new();
        smoke.load_rom_bytes(&build_gb_bench_smoke_rom()).unwrap();
        assert_eq!(wasmulator_gb::GB_BOOT_ROM_BYTES, 256);
        assert_eq!(wasmulator_gb::GBC_BOOT_ROM_BYTES, 2304);
    }

    #[cfg(feature = "sys-psx")]
    #[test]
    fn psx_factory_options_cheats_firmware_and_routing() {
        let factory = DefaultMachineFactory;
        let mut cfg = MachineLaunchConfig::new(SystemId::Psx, None);
        cfg.region = Some(String::from("pal"));
        cfg.psx_scale = Some(3);
        cfg.psx_pgxp = Some(false);
        cfg.psx_dither = Some(false);
        cfg.psx_controller = Some(String::from("digital"));
        let machine = factory.create(&cfg).unwrap();
        assert_eq!(machine.descriptor().id, SystemId::Psx);
        let psx = machine.as_any().downcast_ref::<PsxMachine>().unwrap();
        assert_eq!(psx.config().region, PsxRegion::Pal);
        assert_eq!(psx.config().video.resolution_scale, 3);
        assert!(!psx.config().video.pgxp_enabled);
        assert!(!psx.config().video.dithering);
        assert_eq!(psx.config().controller_mode, PsxControllerMode::Digital);
        assert!(psx.config().software_3d_enabled);

        // Invalid region, 3D scale, and controller mode rejected cleanly
        let mut bad = MachineLaunchConfig::new(SystemId::Psx, None);
        bad.region = Some(String::from("secam"));
        assert!(matches!(
            factory.create(&bad),
            Err(CliError::InvalidArgument(_))
        ));
        bad.region = None;
        bad.psx_scale = Some(5);
        assert!(matches!(
            factory.create(&bad),
            Err(CliError::InvalidArgument(_))
        ));
        bad.psx_scale = None;
        bad.psx_controller = Some(String::from("mouse"));
        assert!(matches!(
            factory.create(&bad),
            Err(CliError::InvalidArgument(_))
        ));

        // Firmware slot normalization
        assert_eq!(
            normalize_firmware_slot_id(SystemId::Psx, "psx-bios", Path::new("scph.bin")),
            psx_firmware_ids::BIOS
        );
        assert_eq!(
            normalize_firmware_slot_id(SystemId::Psx, "bios", Path::new("scph.bin")),
            psx_firmware_ids::BIOS
        );

        // Media slot routing
        for disc in [
            "game.cue",
            "game.chd",
            "game.iso",
            "game.bin",
            "demo.psexe",
            "demo.psx",
            "set.m3u",
        ] {
            assert_eq!(
                resolve_primary_media_slot(SystemId::Psx, Path::new(disc)),
                psx_media_slots::DISC
            );
        }
        assert_eq!(
            resolve_primary_media_slot(SystemId::Psx, Path::new("card0.mcr")),
            psx_media_slots::MC0
        );
        assert_eq!(
            resolve_primary_media_slot(SystemId::Psx, Path::new("card1.mc1")),
            psx_media_slots::MC1
        );

        // PSX GameShark (static 80/30, multi-line conditional D0 + slide 50) + Raw cheats
        let engine = parse_cheat_specs(
            SystemId::Psx,
            &[String::from(
                "80020010 03E7, D0020020 0001; 30020024 005A, 50000202 0001; 80020030 0010, 00020040:16:BEEF",
            )],
        )
        .unwrap();
        assert!(engine.table().entries().len() >= 4);
    }

    #[cfg(feature = "sys-pc88")]
    #[test]
    fn pc88_factory_options_firmware_routing_and_smoke_disk() {
        let factory = DefaultMachineFactory;
        for (raw_prof, exp_prof) in [
            ("mk2sr", Pc88Profile::Mk2Sr),
            ("pc8801mk2sr", Pc88Profile::Mk2Sr),
            ("ma", Pc88Profile::Ma),
            ("pc8801ma", Pc88Profile::Ma),
        ] {
            for (raw_mode, exp_mode) in [
                ("v2", Pc88BootMode::V2),
                ("v1h", Pc88BootMode::V1H),
                ("v1s", Pc88BootMode::V1S),
                ("n", Pc88BootMode::N),
            ] {
                let mut cfg = MachineLaunchConfig::new(SystemId::Pc88, None);
                cfg.profile = Some(raw_prof.to_string());
                cfg.pc88_mode = Some(raw_mode.to_string());
                cfg.pc88_scanlines = true;
                let machine = factory.create(&cfg).unwrap();
                assert_eq!(machine.descriptor().id, SystemId::Pc88);
                let pc88 = machine.as_any().downcast_ref::<Pc88Machine>().unwrap();
                assert_eq!(pc88.config().profile, exp_prof);
                assert_eq!(pc88.config().mode, exp_mode);
                assert!(pc88.config().scanlines_200);
            }
        }

        // Invalid profile & boot mode rejected cleanly
        let mut bad = MachineLaunchConfig::new(SystemId::Pc88, None);
        bad.profile = Some(String::from("pc98"));
        assert!(matches!(
            factory.create(&bad),
            Err(CliError::InvalidArgument(_))
        ));
        bad.profile = None;
        bad.pc88_mode = Some(String::from("v3"));
        assert!(matches!(
            factory.create(&bad),
            Err(CliError::InvalidArgument(_))
        ));

        // Firmware slot normalization across all 7 PC-88 slots
        assert_eq!(
            normalize_firmware_slot_id(SystemId::Pc88, "pc88-n88", Path::new("n88.rom")),
            pc88_firmware_ids::N88
        );
        assert_eq!(
            normalize_firmware_slot_id(SystemId::Pc88, "n88-0", Path::new("n88_0.rom")),
            pc88_firmware_ids::N88_0
        );
        assert_eq!(
            normalize_firmware_slot_id(SystemId::Pc88, "n88-1", Path::new("n88_1.rom")),
            pc88_firmware_ids::N88_1
        );
        assert_eq!(
            normalize_firmware_slot_id(SystemId::Pc88, "n88-2", Path::new("n88_2.rom")),
            pc88_firmware_ids::N88_2
        );
        assert_eq!(
            normalize_firmware_slot_id(SystemId::Pc88, "n88-3", Path::new("n88_3.rom")),
            pc88_firmware_ids::N88_3
        );
        assert_eq!(
            normalize_firmware_slot_id(SystemId::Pc88, "disk", Path::new("disk.rom")),
            pc88_firmware_ids::DISK
        );
        assert_eq!(
            normalize_firmware_slot_id(SystemId::Pc88, "bios", Path::new("my_kanji.rom")),
            pc88_firmware_ids::KANJI
        );

        // Media slot routing
        assert_eq!(
            resolve_primary_media_slot(SystemId::Pc88, Path::new("disk.d88")),
            pc88_media_slots::DRIVE_1
        );
        assert_eq!(
            resolve_primary_media_slot(SystemId::Pc88, Path::new("disk.d77")),
            pc88_media_slots::DRIVE_1
        );
        assert_eq!(
            resolve_primary_media_slot(SystemId::Pc88, Path::new("disk.dsk")),
            pc88_media_slots::DRIVE_1
        );
        assert_eq!(
            resolve_primary_media_slot(SystemId::Pc88, Path::new("tape.t88")),
            pc88_media_slots::CASSETTE
        );
        assert_eq!(
            resolve_primary_media_slot(SystemId::Pc88, Path::new("tape.cmt")),
            pc88_media_slots::CASSETTE
        );

        // Diskless PC-8801 `mount_launch_assets` leaves Drive 1 unmounted so HLE / BYO N88-BASIC
        // launches cleanly without forcing a synthetic disk (bench handles synthetic smoke separately).
        let empty_cfg = MachineLaunchConfig::new(SystemId::Pc88, None);
        let mut machine = factory.create(&empty_cfg).unwrap();
        mount_launch_assets(&mut *machine, &empty_cfg).unwrap();
        let pc88 = machine.as_any().downcast_ref::<Pc88Machine>().unwrap();
        assert!(!pc88.bus().sub.fdc.is_disk_mounted(0));
        assert!(!pc88.bus().sub.fdc.is_disk_mounted(1));

        // Raw RAM cheats parse cleanly on SystemId::Pc88
        let engine =
            parse_cheat_specs(SystemId::Pc88, &[String::from("B050:8:77,0:B052:16:1234")]).unwrap();
        assert_eq!(engine.table().entries().len(), 2);
    }

    #[test]
    fn factory_respects_per_system_cargo_features() {
        let factory = DefaultMachineFactory;
        let cases: &[(SystemId, bool, &str)] = &[
            (SystemId::Nes, cfg!(feature = "sys-nes"), "sys-nes"),
            (SystemId::Msx, cfg!(feature = "sys-msx"), "sys-msx"),
            (SystemId::Snes, cfg!(feature = "sys-snes"), "sys-snes"),
            (SystemId::Nds, cfg!(feature = "sys-nds"), "sys-nds"),
            (SystemId::Psp, cfg!(feature = "sys-psp"), "sys-psp"),
            (SystemId::Gba, cfg!(feature = "sys-gba"), "sys-gba"),
            (SystemId::Gb, cfg!(feature = "sys-gb"), "sys-gb"),
            (SystemId::Psx, cfg!(feature = "sys-psx"), "sys-psx"),
            (SystemId::Pce, cfg!(feature = "sys-pce"), "sys-pce"),
            (SystemId::Pc88, cfg!(feature = "sys-pc88"), "sys-pc88"),
            (SystemId::Md, cfg!(feature = "sys-md"), "sys-md"),
            (SystemId::Sega32x, cfg!(feature = "sys-32x"), "sys-32x"),
            (SystemId::Sms, cfg!(feature = "sys-sms"), "sys-sms"),
            (SystemId::X68k, cfg!(feature = "sys-x68k"), "sys-x68k"),
            (SystemId::Pc98, cfg!(feature = "sys-pc98"), "sys-pc98"),
            (SystemId::N64, cfg!(feature = "sys-n64"), "sys-n64"),
            (SystemId::Dc, cfg!(feature = "sys-dc"), "sys-dc"),
            (SystemId::Saturn, cfg!(feature = "sys-saturn"), "sys-saturn"),
        ];
        for &(sys, enabled, feat) in cases {
            let cfg = MachineLaunchConfig::new(sys, None);
            let res = factory.create(&cfg);
            if enabled {
                let machine = res.expect("enabled system feature must construct machine");
                assert_eq!(machine.descriptor().id, sys);
            } else {
                let err = res
                    .err()
                    .expect("disabled system feature must return error");
                assert!(
                    matches!(err, CliError::UnsupportedSystem(_)),
                    "expected UnsupportedSystem for disabled {sys}, got {err:?}"
                );
                assert!(
                    err.to_string().contains(feat),
                    "error message must name Cargo feature '{feat}': {err}"
                );
            }
        }
    }

    #[cfg(feature = "sys-pce")]
    #[test]
    fn pce_factory_options_cheats_firmware_and_smoke_rom() {
        let factory = DefaultMachineFactory;
        let mut cfg = MachineLaunchConfig::new(SystemId::Pce, None);
        cfg.profile = Some(String::from("supergrafx"));
        cfg.pce_color_space = Some(String::from("composite"));
        cfg.pce_sprite_limit = Some(false);
        cfg.pce_pad_mode = Some(String::from("6-button"));
        cfg.pce_turbo_i = true;
        cfg.pce_turbo_ii = true;
        let machine = factory.create(&cfg).unwrap();
        assert_eq!(machine.descriptor().id, SystemId::Pce);
        let pce = machine.as_any().downcast_ref::<PceMachine>().unwrap();
        assert_eq!(pce.config().profile, PceHardwareProfile::SuperGrafx);
        assert_eq!(pce.config().video.color_space, PceColorSpace::Composite);
        assert!(!pce.config().video.sprite_limit);
        assert_eq!(pce.config().pad.mode, PcePadMode::SixButton);
        assert!(pce.config().pad.turbo_i);
        assert!(pce.config().pad.turbo_ii);

        // Invalid profile, color space, and pad mode rejected cleanly
        let mut bad = MachineLaunchConfig::new(SystemId::Pce, None);
        bad.profile = Some(String::from("pce99"));
        assert!(matches!(
            factory.create(&bad),
            Err(CliError::InvalidArgument(_))
        ));
        bad.profile = None;
        bad.pce_color_space = Some(String::from("yuv"));
        assert!(matches!(
            factory.create(&bad),
            Err(CliError::InvalidArgument(_))
        ));
        bad.pce_color_space = None;
        bad.pce_pad_mode = Some(String::from("12-button"));
        assert!(matches!(
            factory.create(&bad),
            Err(CliError::InvalidArgument(_))
        ));

        // Firmware slot normalization
        assert_eq!(
            normalize_firmware_slot_id(SystemId::Pce, "pce-syscard", Path::new("syscard3.pce")),
            pce_firmware_ids::PCE_SYSCARD
        );
        assert_eq!(
            normalize_firmware_slot_id(SystemId::Pce, "syscard", Path::new("syscard3.pce")),
            pce_firmware_ids::PCE_SYSCARD
        );
        assert_eq!(
            normalize_firmware_slot_id(SystemId::Pce, "bios", Path::new("syscard3.pce")),
            pce_firmware_ids::PCE_SYSCARD
        );

        // Media slot routing
        assert_eq!(
            resolve_primary_media_slot(SystemId::Pce, Path::new("game.pce")),
            pce_media_slots::HUCARD
        );
        assert_eq!(
            resolve_primary_media_slot(SystemId::Pce, Path::new("game.sgx")),
            pce_media_slots::HUCARD
        );
        for disc in ["disc.cue", "disc.chd", "disc.iso", "disc.bin"] {
            assert_eq!(
                resolve_primary_media_slot(SystemId::Pce, Path::new(disc)),
                pce_media_slots::CDROM_DISC
            );
        }
        assert_eq!(
            resolve_primary_media_slot(SystemId::Pce, Path::new("bram.brm")),
            pce_media_slots::BRAM
        );
        assert_eq!(
            resolve_primary_media_slot(SystemId::Pce, Path::new("bram.sav")),
            pce_media_slots::BRAM
        );

        // Synthetic bench smoke ROM loads cleanly in PceMachine
        let mut smoke = PceMachine::new();
        smoke
            .load_hucard_bytes(&build_pce_bench_smoke_rom())
            .unwrap();
    }

    #[test]
    fn parse_cheat_specs_supports_pce_raw_and_rom_cheats() {
        let engine = parse_cheat_specs(
            SystemId::Pce,
            &[String::from(
                "2010:63,1F0020:16:03E7;02:180000:8:7F,ROM:028123:EA=A9",
            )],
        )
        .unwrap();
        assert_eq!(engine.table().entries().len(), 4);
    }

    #[cfg(feature = "sys-md")]
    #[test]
    fn md_factory_options_cheats_and_routing() {
        let factory = DefaultMachineFactory;
        let mut cfg = MachineLaunchConfig::new(SystemId::Md, None);
        cfg.region = Some(String::from("pal"));
        cfg.md_pad_mode = Some(String::from("3-button"));
        cfg.md_deinterlace = Some(String::from("bob"));
        cfg.md_composite_blend = true;
        cfg.md_sprite_limit = Some(false);
        cfg.md_ym2612_ladder = Some(false);
        let machine = factory.create(&cfg).unwrap();
        assert_eq!(machine.descriptor().id, SystemId::Md);
        let md = machine.as_any().downcast_ref::<MdMachine>().unwrap();
        assert_eq!(md.config().region, MdRegionSetting::Pal);
        assert_eq!(md.config().pad_mode, MdPadMode::ThreeButton);
        assert!(md.config().video_options.deinterlace_bob);
        assert!(md.config().video_options.composite_blend);
        assert!(!md.config().video_options.sprite_limit);
        assert!(!md.config().video_options.ym2612_ladder);

        // Invalid region / pad mode / deinterlace rejected cleanly
        let mut bad = MachineLaunchConfig::new(SystemId::Md, None);
        bad.region = Some(String::from("secam"));
        assert!(matches!(
            factory.create(&bad),
            Err(CliError::InvalidArgument(_))
        ));
        bad.region = None;
        bad.md_pad_mode = Some(String::from("12-button"));
        assert!(matches!(
            factory.create(&bad),
            Err(CliError::InvalidArgument(_))
        ));
        bad.md_pad_mode = None;
        bad.md_deinterlace = Some(String::from("linear"));
        assert!(matches!(
            factory.create(&bad),
            Err(CliError::InvalidArgument(_))
        ));

        assert_eq!(
            resolve_primary_media_slot(SystemId::Md, Path::new("game.md")),
            md_media_slots::CARTRIDGE
        );
        assert_eq!(
            resolve_primary_media_slot(SystemId::Md, Path::new("save.srm")),
            md_media_slots::SAVE
        );

        // MD Game Genie (2 bytes) + PAR ROM (2 bytes) + PAR RAM (2 entries) + Raw (1 entry) = 7
        let engine = parse_cheat_specs(
            SystemId::Md,
            &[String::from(
                "REBT-A6XJ,000400:6006;FF0020:03E7,FF0024:63,0030:8:55",
            )],
        )
        .unwrap();
        assert_eq!(engine.table().entries().len(), 7);
        assert_eq!(engine.table().active_rom_cheats().count(), 4);
        assert_eq!(engine.table().active_ram_cheats().count(), 3);
    }

    #[cfg(feature = "sys-sms")]
    #[test]
    fn sms_factory_options_cheats_firmware_and_routing() {
        let factory = DefaultMachineFactory;
        let mut cfg = MachineLaunchConfig::new(SystemId::Sms, None);
        cfg.profile = Some(String::from("game-gear"));
        cfg.sms_fm_mode = Some(String::from("off"));
        cfg.sms_sprite_limit = Some(false);
        cfg.sms_gg_lcd_cc = Some(false);
        let machine = factory.create(&cfg).unwrap();
        assert_eq!(machine.descriptor().id, SystemId::Sms);
        let sms = machine.as_any().downcast_ref::<SmsMachine>().unwrap();
        assert_eq!(sms.profile(), SmsProfile::GameGear);
        assert_eq!(sms.video_options().fm_mode, SmsFmMode::Off);
        assert!(!sms.video_options().sprite_limit);
        assert!(!sms.video_options().gg_lcd_cc);

        // Invalid profile & FM mode rejected cleanly
        let mut bad = MachineLaunchConfig::new(SystemId::Sms, None);
        bad.profile = Some(String::from("mark99"));
        assert!(matches!(
            factory.create(&bad),
            Err(CliError::InvalidArgument(_))
        ));
        bad.profile = None;
        bad.sms_fm_mode = Some(String::from("always"));
        assert!(matches!(
            factory.create(&bad),
            Err(CliError::InvalidArgument(_))
        ));

        // Firmware slot normalization
        assert_eq!(
            normalize_firmware_slot_id(SystemId::Sms, "sms-bios", Path::new("bios.sms")),
            sms_firmware_ids::SMS_BIOS
        );
        assert_eq!(
            normalize_firmware_slot_id(SystemId::Sms, "gg-bios", Path::new("bios.gg")),
            sms_firmware_ids::GG_BIOS
        );
        assert_eq!(
            normalize_firmware_slot_id(SystemId::Sms, "bios", Path::new("my_gg_bios.bin")),
            sms_firmware_ids::GG_BIOS
        );

        assert_eq!(
            resolve_primary_media_slot(SystemId::Sms, Path::new("game.sms")),
            sms_media_slots::CARTRIDGE
        );
        assert_eq!(
            resolve_primary_media_slot(SystemId::Sms, Path::new("save.sav")),
            sms_media_slots::SAVE
        );

        // SMS Game Genie (6/9-char) + PAR + Raw cheats parse cleanly
        let engine = parse_cheat_specs(
            SystemId::Sms,
            &[String::from("3E1-23F,FF4-564-AF8;00C123-09,0200:8:42")],
        )
        .unwrap();
        assert_eq!(engine.table().entries().len(), 4);
    }

    #[cfg(feature = "sys-x68k")]
    #[test]
    fn x68k_factory_options_firmware_slots_and_cheats() {
        let factory = DefaultMachineFactory;
        let mut cfg = MachineLaunchConfig::new(SystemId::X68k, None);
        cfg.profile = Some(String::from("x68030"));
        cfg.x68k_ram_mb = Some(8);
        cfg.x68k_gvram = Some(false);
        cfg.x68k_extended_sprites = true;
        let machine = factory.create(&cfg).unwrap();
        assert_eq!(machine.descriptor().id, SystemId::X68k);
        let x68k = machine.as_any().downcast_ref::<X68kMachine>().unwrap();
        assert_eq!(x68k.profile(), X68kProfile::X68030);
        assert_eq!(x68k.ram_mb(), 8);
        assert!(!x68k.video_options().gvram_enabled);
        assert!(x68k.video_options().extended_sprite_limit);

        let mut bad = MachineLaunchConfig::new(SystemId::X68k, None);
        bad.profile = Some(String::from("x68060"));
        assert!(matches!(
            factory.create(&bad),
            Err(CliError::InvalidArgument(_))
        ));

        assert_eq!(
            normalize_firmware_slot_id(SystemId::X68k, "x68k-ipl", Path::new("iplrom.dat")),
            x68k_firmware_ids::IPL
        );
        assert_eq!(
            normalize_firmware_slot_id(SystemId::X68k, "cgrom", Path::new("cgrom.dat")),
            x68k_firmware_ids::CGROM
        );
        assert_eq!(
            normalize_firmware_slot_id(SystemId::X68k, "scsi", Path::new("scsi.dat")),
            x68k_firmware_ids::SCSI
        );
        assert_eq!(
            normalize_firmware_slot_id(SystemId::X68k, "bios", Path::new("my_cgrom.bin")),
            x68k_firmware_ids::CGROM
        );

        assert_eq!(
            resolve_primary_media_slot(SystemId::X68k, Path::new("disk.xdf")),
            x68k_media_slots::FDD0
        );
        assert_eq!(
            resolve_primary_media_slot(SystemId::X68k, Path::new("disk.dim")),
            x68k_media_slots::FDD0
        );
        assert_eq!(
            resolve_primary_media_slot(SystemId::X68k, Path::new("drive.hdf")),
            x68k_media_slots::HDD0
        );
        assert_eq!(
            resolve_primary_media_slot(SystemId::X68k, Path::new("drive.hds")),
            x68k_media_slots::HDD0
        );

        let engine = parse_cheat_specs(
            SystemId::X68k,
            &[String::from("010010:8:7A,1:000010:32:DEADBEEF")],
        )
        .unwrap();
        assert_eq!(engine.table().entries().len(), 2);
    }

    #[cfg(feature = "sys-pc98")]
    #[test]
    fn pc98_factory_options_firmware_routing_and_smoke_fdi() {
        let factory = DefaultMachineFactory;
        for (raw_prof, exp_prof) in [
            ("pc9801vm", Pc98Profile::Pc9801Vm),
            ("pc9801vx", Pc98Profile::Pc9801Vx),
            ("pc9821", Pc98Profile::Pc9821),
        ] {
            for (raw_snd, exp_snd) in [
                ("auto", wasmulator_pc98::Pc98SoundBoard::Auto),
                ("26k", wasmulator_pc98::Pc98SoundBoard::Board26k),
                ("86", wasmulator_pc98::Pc98SoundBoard::Board86),
                ("86-cs4231", wasmulator_pc98::Pc98SoundBoard::Board86Cs4231),
            ] {
                let mut cfg = MachineLaunchConfig::new(SystemId::Pc98, None);
                cfg.profile = Some(raw_prof.to_string());
                cfg.pc98_sound = Some(raw_snd.to_string());
                cfg.pc98_scanlines = true;
                let machine = factory.create(&cfg).unwrap();
                assert_eq!(machine.descriptor().id, SystemId::Pc98);
                let pc98 = machine.as_any().downcast_ref::<Pc98Machine>().unwrap();
                assert_eq!(pc98.config().profile, exp_prof);
                assert_eq!(pc98.config().sound_board, exp_snd);
                assert!(pc98.config().scanlines_24k);
            }
        }

        // Invalid profile & sound board rejected cleanly
        let mut bad = MachineLaunchConfig::new(SystemId::Pc98, None);
        bad.profile = Some(String::from("pc9899"));
        assert!(matches!(
            factory.create(&bad),
            Err(CliError::InvalidArgument(_))
        ));
        bad.profile = None;
        bad.pc98_sound = Some(String::from("sb16"));
        assert!(matches!(
            factory.create(&bad),
            Err(CliError::InvalidArgument(_))
        ));

        // All 4 optional BYO firmware slots normalize cleanly
        assert_eq!(
            normalize_firmware_slot_id(SystemId::Pc98, "pc98-bios", Path::new("bios.rom")),
            pc98_firmware_ids::BIOS
        );
        assert_eq!(
            normalize_firmware_slot_id(SystemId::Pc98, "pc98-font", Path::new("font.rom")),
            pc98_firmware_ids::FONT
        );
        assert_eq!(
            normalize_firmware_slot_id(SystemId::Pc98, "pc98-sound", Path::new("sound.rom")),
            pc98_firmware_ids::SOUND
        );
        assert_eq!(
            normalize_firmware_slot_id(SystemId::Pc98, "pc98-itf", Path::new("itf.rom")),
            pc98_firmware_ids::ITF
        );
        assert_eq!(
            normalize_firmware_slot_id(SystemId::Pc98, "bios", Path::new("my_font.rom")),
            pc98_firmware_ids::FONT
        );
        assert_eq!(
            normalize_firmware_slot_id(SystemId::Pc98, "bios", Path::new("my_sound.rom")),
            pc98_firmware_ids::SOUND
        );
        assert_eq!(
            normalize_firmware_slot_id(SystemId::Pc98, "bios", Path::new("my_itf.rom")),
            pc98_firmware_ids::ITF
        );

        // Media slot routing
        for fdd in [
            "boot.fdi", "boot.d88", "boot.d98", "boot.hdm", "boot.nfd", "boot.xdf",
        ] {
            assert_eq!(
                resolve_primary_media_slot(SystemId::Pc98, Path::new(fdd)),
                pc98_media_slots::FDD0
            );
        }
        for hdd in ["drive.hdi", "drive.nhd", "drive.thd"] {
            assert_eq!(
                resolve_primary_media_slot(SystemId::Pc98, Path::new(hdd)),
                pc98_media_slots::HDD0
            );
        }
        for cd in ["disc.cue", "disc.iso", "disc.chd"] {
            assert_eq!(
                resolve_primary_media_slot(SystemId::Pc98, Path::new(cd)),
                pc98_media_slots::CDROM
            );
        }

        // Diskless PC-98 stays cleanly diskless (boots HLE BIOS Kanji welcome screen)
        let empty_cfg = MachineLaunchConfig::new(SystemId::Pc98, None);
        let mut machine = factory.create(&empty_cfg).unwrap();
        mount_launch_assets(&mut *machine, &empty_cfg).unwrap();
        let pc98 = machine.as_any().downcast_ref::<Pc98Machine>().unwrap();
        assert!(!pc98.bus().storage.fdc.is_disk_mounted(0));
        assert!(pc98.bus().storage.hdd0.is_none());

        // Raw RAM cheats parse cleanly on SystemId::Pc98
        let engine =
            parse_cheat_specs(SystemId::Pc98, &[String::from("1000:8:AB,0:1004:16:1234")]).unwrap();
        assert_eq!(engine.table().entries().len(), 2);
    }

    #[cfg(feature = "sys-n64")]
    #[test]
    fn factory_n64_config_slots_native_jit_and_gameshark_cheats() {
        let factory = DefaultMachineFactory;
        let mut cfg = MachineLaunchConfig::new(SystemId::N64, None);
        cfg.region = Some(String::from("pal"));
        cfg.n64_scale = Some(2);
        cfg.n64_rsp_mode = Some(String::from("hle"));
        cfg.n64_rdp_mode = Some(String::from("hle"));
        cfg.n64_expansion_pak = Some(false);
        cfg.n64_vi_aa_divot = Some(false);
        cfg.n64_vi_gamma = Some(false);
        cfg.n64_widescreen = true;
        cfg.n64_pak = vec![
            String::from("rumble"),
            String::from("2=none"),
            String::from("3=mempak"),
            String::from("4=rumble"),
        ];
        let mut machine = factory.create(&cfg).unwrap();
        mount_launch_assets(&mut *machine, &cfg).unwrap();
        assert_eq!(machine.descriptor().id, SystemId::N64);
        let n64 = machine.as_any().downcast_ref::<N64Machine>().unwrap();
        assert!(n64.effective_is_pal());
        assert!(!n64.config().expansion_pak);
        assert_eq!(n64.config().rsp_mode, RspMode::Hle);
        assert_eq!(n64.video_options().rdp_mode, N64RdpMode::Hle);
        assert_eq!(n64.video_options().internal_scale, 2);
        assert!(n64.video_options().widescreen_16x9);
        assert_eq!(
            n64.config().controller_paks,
            [
                N64PakKind::Rumble,
                N64PakKind::None,
                N64PakKind::Mempak,
                N64PakKind::Rumble,
            ]
        );

        // Verify parse_n64_pak_specs shorthand, multi-port override, and error handling.
        assert_eq!(
            parse_n64_pak_specs(&[String::from("none")]).unwrap(),
            [
                N64PakKind::None,
                N64PakKind::Mempak,
                N64PakKind::Mempak,
                N64PakKind::Mempak,
            ]
        );
        assert_eq!(
            parse_n64_pak_specs(&[String::from("1=rumble,2=none"), String::from("4=rumble")])
                .unwrap(),
            [
                N64PakKind::Rumble,
                N64PakKind::None,
                N64PakKind::Mempak,
                N64PakKind::Rumble,
            ]
        );
        assert!(parse_n64_pak_specs(&[String::from("0=rumble")]).is_err());
        assert!(parse_n64_pak_specs(&[String::from("5=rumble")]).is_err());
        assert!(parse_n64_pak_specs(&[String::from("2=bogus")]).is_err());
        assert!(parse_n64_pak_specs(&[String::from("")]).is_err());

        #[cfg(feature = "native-jit")]
        {
            let mut jit_cfg = MachineLaunchConfig::new(SystemId::N64, None);
            jit_cfg.native_jit = true;
            let jit_m = factory.create(&jit_cfg).unwrap();
            let n64_jit = jit_m.as_any().downcast_ref::<N64Machine>().unwrap();
            assert!(n64_jit.native_jit_enabled());
        }

        // Invalid N64 options rejected cleanly
        let mut bad = MachineLaunchConfig::new(SystemId::N64, None);
        bad.n64_rsp_mode = Some(String::from("bogus"));
        assert!(factory.create(&bad).is_err());

        // Media slot routing
        for rom in ["demo.z64", "demo.v64", "demo.n64"] {
            assert_eq!(
                resolve_primary_media_slot(SystemId::N64, Path::new(rom)),
                n64_media_slots::CARTRIDGE
            );
        }
        for save in ["save.eep", "save.sra", "save.fla", "save.sav"] {
            assert_eq!(
                resolve_primary_media_slot(SystemId::N64, Path::new(save)),
                n64_media_slots::SAVE
            );
        }
        assert_eq!(
            resolve_primary_media_slot(SystemId::N64, Path::new("p1.mpk")),
            n64_media_slots::MEMPAK1
        );

        // N64 GameShark (80/81 + multi-line conditional D0 + repeater 50) + Big-Endian Raw RAM
        let engine = parse_cheat_specs(
            SystemId::N64,
            &[String::from(
                "80000100 007F,81000102 CAFE,D0000100 007F; 80000104 0099,000108:2:1234",
            )],
        )
        .unwrap();
        assert_eq!(engine.table().entries().len(), 4);
    }

    #[cfg(feature = "sys-dc")]
    #[test]
    fn factory_dc_config_slots_native_jit_and_codebreaker_cheats() {
        let factory = DefaultMachineFactory;
        let mut cfg = MachineLaunchConfig::new(SystemId::Dc, None);
        cfg.region = Some(String::from("pal"));
        cfg.dc_cable = Some(String::from("rgb"));
        cfg.dc_scale = Some(3);
        cfg.dc_oit = Some(false);
        cfg.dc_modifier_volumes = Some(false);
        cfg.dc_show_vmu_lcd = Some(false);
        cfg.dc_widescreen = true;
        cfg.dc_maple = vec![
            String::from("1=vmu"),
            String::from("2=rumble"),
            String::from("3=none"),
            String::from("4=vmu+rumble"),
        ];
        let machine = factory.create(&cfg).unwrap();
        assert_eq!(machine.descriptor().id, SystemId::Dc);
        let dc = machine.as_any().downcast_ref::<DcMachine>().unwrap();
        assert!(dc.effective_is_pal());
        assert_eq!(dc.config().cable, DcCableKind::Rgb);
        assert_eq!(dc.video_options().internal_scale, 3);
        assert!(!dc.video_options().oit_enabled);
        assert!(!dc.video_options().modifier_volumes);
        assert!(!dc.video_options().show_vmu_lcd);
        assert!(dc.video_options().widescreen_16x9);
        assert_eq!(
            dc.config().maple_ports,
            [
                DcMapleSlotKind::VmuOnly,
                DcMapleSlotKind::RumbleOnly,
                DcMapleSlotKind::None,
                DcMapleSlotKind::VmuRumble,
            ]
        );

        // Verify parse_dc_maple_specs shorthand, comma-separated multi-port override, and validation.
        assert_eq!(
            parse_dc_maple_specs(&[String::from("none")]).unwrap(),
            [
                DcMapleSlotKind::None,
                DcMapleSlotKind::VmuRumble,
                DcMapleSlotKind::VmuRumble,
                DcMapleSlotKind::VmuRumble,
            ]
        );
        assert_eq!(
            parse_dc_maple_specs(&[String::from("1=vmu,2=rumble"), String::from("4=none")])
                .unwrap(),
            [
                DcMapleSlotKind::VmuOnly,
                DcMapleSlotKind::RumbleOnly,
                DcMapleSlotKind::VmuRumble,
                DcMapleSlotKind::None,
            ]
        );
        assert!(parse_dc_maple_specs(&[String::from("0=vmu")]).is_err());
        assert!(parse_dc_maple_specs(&[String::from("5=vmu")]).is_err());
        assert!(parse_dc_maple_specs(&[String::from("2=bogus")]).is_err());
        assert!(parse_dc_maple_specs(&[String::from("")]).is_err());

        // Cable `pal` implies PAL region when `--region` is omitted.
        let mut pal_cable_cfg = MachineLaunchConfig::new(SystemId::Dc, None);
        pal_cable_cfg.dc_cable = Some(String::from("pal"));
        let pal_m = factory.create(&pal_cable_cfg).unwrap();
        let pal_dc = pal_m.as_any().downcast_ref::<DcMachine>().unwrap();
        assert!(pal_dc.effective_is_pal());
        assert_eq!(pal_dc.config().cable, DcCableKind::Composite);

        #[cfg(feature = "native-jit")]
        {
            let mut jit_cfg = MachineLaunchConfig::new(SystemId::Dc, None);
            jit_cfg.native_jit = true;
            let jit_m = factory.create(&jit_cfg).unwrap();
            let dc_jit = jit_m.as_any().downcast_ref::<DcMachine>().unwrap();
            assert!(dc_jit.native_jit_enabled());
        }

        // Invalid DC cable rejected cleanly.
        let mut bad = MachineLaunchConfig::new(SystemId::Dc, None);
        bad.dc_cable = Some(String::from("bogus"));
        assert!(factory.create(&bad).is_err());

        // Firmware normalization & media slot routing.
        assert_eq!(
            normalize_firmware_slot_id(SystemId::Dc, "dc-bios", Path::new("dc_boot.bin")),
            dc_firmware_ids::BIOS
        );
        assert_eq!(
            normalize_firmware_slot_id(SystemId::Dc, "flash", Path::new("dc_flash.bin")),
            dc_firmware_ids::FLASH
        );
        for disc in [
            "disc.gdi",
            "disc.chd",
            "disc.cdi",
            "demo.elf",
            "1st_read.bin",
        ] {
            assert_eq!(
                resolve_primary_media_slot(SystemId::Dc, Path::new(disc)),
                dc_media_slots::DISC
            );
        }
        assert_eq!(
            resolve_primary_media_slot(SystemId::Dc, Path::new("a1.vmu")),
            dc_media_slots::VMU_A1
        );
        assert_eq!(
            resolve_primary_media_slot(SystemId::Dc, Path::new("b1.vmu2")),
            dc_media_slots::VMU_B1
        );

        // Dreamcast CodeBreaker (00/01/02 + multi-line conditional 0E) + Little-Endian Raw RAM
        let engine = parse_cheat_specs(
            SystemId::Dc,
            &[String::from(
                "00000100 0000007F,02000104 12345678,0E000104 00000000; 01000108 0000BEEF,00010C:2:CAFE",
            )],
        )
        .unwrap();
        assert_eq!(engine.table().entries().len(), 4);
    }

    #[cfg(feature = "sys-saturn")]
    #[test]
    fn default_factory_creates_saturn_with_config_firmware_media_and_cheats() {
        let factory = DefaultMachineFactory;
        let mut cfg = MachineLaunchConfig::new(SystemId::Saturn, None);
        cfg.region = Some(String::from("pal"));
        cfg.saturn_scale = Some(4);
        cfg.saturn_mesh_smooth = Some(true);
        cfg.saturn_deinterlace_bob = Some(true);
        cfg.saturn_cart_slot = Some(String::from("ram-4m"));
        cfg.saturn_pad_mode = Some(String::from("3d-pad"));
        let machine = factory.create(&cfg).unwrap();
        assert_eq!(machine.descriptor().id, SystemId::Saturn);
        let sat = machine.as_any().downcast_ref::<SaturnMachine>().unwrap();
        assert_eq!(sat.config().region, SaturnRegion::Pal);
        assert_eq!(sat.config().cart_slot, SaturnCartSlot::Ram4M);
        assert_eq!(sat.config().pad_mode, SaturnPadMode::Pad3D);
        assert_eq!(sat.video_options().internal_scale, 4);
        assert!(sat.video_options().mesh_smooth_alpha);
        assert!(sat.video_options().deinterlace_bob);

        #[cfg(feature = "native-jit")]
        {
            let mut jit_cfg = MachineLaunchConfig::new(SystemId::Saturn, None);
            jit_cfg.native_jit = true;
            let jit_m = factory.create(&jit_cfg).unwrap();
            let sat_jit = jit_m.as_any().downcast_ref::<SaturnMachine>().unwrap();
            assert!(sat_jit.native_jit_enabled());
        }

        let mut bad = MachineLaunchConfig::new(SystemId::Saturn, None);
        bad.saturn_cart_slot = Some(String::from("bogus"));
        assert!(factory.create(&bad).is_err());

        assert_eq!(
            normalize_firmware_slot_id(SystemId::Saturn, "saturn-bios", Path::new("bios.bin")),
            saturn_firmware_ids::BIOS
        );
        assert_eq!(
            normalize_firmware_slot_id(SystemId::Saturn, "bios", Path::new("saturn_bios.bin")),
            saturn_firmware_ids::BIOS
        );
        assert_eq!(
            resolve_primary_media_slot(SystemId::Saturn, Path::new("disc.cue")),
            saturn_media_slots::DISC
        );
        assert_eq!(
            resolve_primary_media_slot(SystemId::Saturn, Path::new("int.bup")),
            saturn_media_slots::BUP_INTERNAL
        );
        assert_eq!(
            resolve_primary_media_slot(SystemId::Saturn, Path::new("cart.bup2")),
            saturn_media_slots::BUP_CART
        );

        let engine = parse_cheat_specs(
            SystemId::Saturn,
            &[String::from("16012340 03E7,36012345 0063,06012348:16:CAFE")],
        )
        .unwrap();
        assert_eq!(engine.table().entries().len(), 3);
    }

    #[cfg(feature = "sys-32x")]
    #[test]
    fn default_factory_creates_sega32x_with_config_firmware_media_and_cheats() {
        let factory = DefaultMachineFactory;
        let mut cfg = MachineLaunchConfig::new(SystemId::Sega32x, None);
        cfg.region = Some(String::from("pal"));
        cfg.sega32x_pad_mode = Some(String::from("3button"));
        cfg.sega32x_composite_blend = Some(true);
        let machine = factory.create(&cfg).unwrap();
        assert_eq!(machine.descriptor().id, SystemId::Sega32x);
        let m32x = machine.as_any().downcast_ref::<Sega32xMachine>().unwrap();
        assert_eq!(m32x.config().region, Sega32xRegion::Pal);
        assert_eq!(m32x.config().pad_mode, Sega32xPadMode::ThreeButton);
        assert!(m32x.config().video_options.composite_blend);

        #[cfg(feature = "native-jit")]
        {
            let mut jit_cfg = MachineLaunchConfig::new(SystemId::Sega32x, None);
            jit_cfg.native_jit = true;
            let jit_m = factory.create(&jit_cfg).unwrap();
            let m32x_jit = jit_m.as_any().downcast_ref::<Sega32xMachine>().unwrap();
            assert!(m32x_jit.use_native_jit());
        }

        let mut bad = MachineLaunchConfig::new(SystemId::Sega32x, None);
        bad.sega32x_pad_mode = Some(String::from("bogus"));
        assert!(factory.create(&bad).is_err());

        assert_eq!(
            normalize_firmware_slot_id(SystemId::Sega32x, "32x-g", Path::new("g.bin")),
            sega32x_firmware_ids::BOOT_G
        );
        assert_eq!(
            normalize_firmware_slot_id(SystemId::Sega32x, "32x-m", Path::new("m.bin")),
            sega32x_firmware_ids::BOOT_M
        );
        assert_eq!(
            normalize_firmware_slot_id(SystemId::Sega32x, "32x-s", Path::new("s.bin")),
            sega32x_firmware_ids::BOOT_S
        );
        assert_eq!(
            resolve_primary_media_slot(SystemId::Sega32x, Path::new("demo.32x")),
            sega32x_media_slots::CARTRIDGE
        );
        assert_eq!(
            resolve_primary_media_slot(SystemId::Sega32x, Path::new("demo.srm")),
            sega32x_media_slots::SAVE
        );

        let engine = parse_cheat_specs(
            SystemId::Sega32x,
            &[String::from("FF0010:0063,06001234:03E7,16001238 CAFE")],
        )
        .unwrap();
        assert_eq!(engine.table().entries().len(), 3);
    }

    #[cfg(feature = "sys-saturn")]
    #[test]
    fn cli_saturn_cue_mount_substitutes_missing_optional_audio_and_fails_missing_track01() {
        let dir = std::env::temp_dir().join(format!(
            "wasmulator-cli-saturn-cue-fallback-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let iso = wasmulator_saturn::build_synthetic_saturn_iso(
            "CLI AUDIO FALLBACK",
            "JTUE",
            &wasmulator_saturn::build_synthetic_smoke_bin(),
        );
        fs::write(dir.join("game.iso"), &iso).unwrap();
        let cue_path = dir.join("game.cue");
        fs::write(
            &cue_path,
            concat!(
                "FILE \"game.iso\" BINARY\n",
                "  TRACK 01 MODE1/2048\n",
                "    INDEX 01 00:00:00\n",
                "    POSTGAP 00:02:00\n",
                "FILE \"02_TITLE.WAV\" WAVE\n",
                "  TRACK 02 AUDIO\n",
                "    PREGAP 00:12:00\n",
                "    INDEX 01 00:00:00\n",
            ),
        )
        .unwrap();

        let factory = DefaultMachineFactory;
        let cfg = MachineLaunchConfig::new(SystemId::Saturn, Some(cue_path.clone()));
        let mut machine = factory.create(&cfg).unwrap();
        mount_launch_assets(&mut *machine, &cfg)
            .expect("CLI Saturn .cue mount should substitute silent missing optional WAV");
        let sat = machine.as_any().downcast_ref::<SaturnMachine>().unwrap();
        assert!(sat.bus().cdblock.has_disc());

        // Missing Track 01 must hard-fail!
        fs::remove_file(dir.join("game.iso")).unwrap();
        let mut machine2 = factory.create(&cfg).unwrap();
        assert!(
            mount_launch_assets(&mut *machine2, &cfg).is_err(),
            "missing Track 01 data file must fail"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(feature = "sys-neogeo")]
    #[test]
    fn default_factory_creates_neogeo_with_config_firmware_media_and_cheats() {
        let factory = DefaultMachineFactory;
        let mut cfg = MachineLaunchConfig::new(SystemId::NeoGeo, None);
        cfg.neogeo_mode = Some(String::from("mvs"));
        cfg.region = Some(String::from("jp"));
        cfg.neogeo_crop_overscan = Some(true);
        cfg.neogeo_sprite_limit = Some(false);
        cfg.neogeo_bios_mode = Some(String::from("hle"));
        cfg.neogeo_dip_switches = Some(0x3C);
        let machine = factory.create(&cfg).unwrap();
        assert_eq!(machine.descriptor().id, SystemId::NeoGeo);
        let ng = machine.as_any().downcast_ref::<NeoGeoMachine>().unwrap();
        assert_eq!(ng.config().machine_mode, NeoGeoMachineMode::Mvs);
        assert_eq!(ng.config().region, NeoGeoRegion::Jp);
        assert!(ng.config().crop_overscan);
        assert!(!ng.config().sprite_limit);
        assert_eq!(ng.config().bios_mode, NeoGeoBiosMode::Hle);
        assert_eq!(ng.config().dip_switches, 0x3C);

        let mut bad = MachineLaunchConfig::new(SystemId::NeoGeo, None);
        bad.neogeo_mode = Some(String::from("bogus"));
        assert!(factory.create(&bad).is_err());

        assert_eq!(
            normalize_firmware_slot_id(SystemId::NeoGeo, "neogeo-bios", Path::new("bios.bin")),
            neogeo_firmware_ids::BIOS
        );
        assert_eq!(
            normalize_firmware_slot_id(SystemId::NeoGeo, "bios", Path::new("bios.bin")),
            neogeo_firmware_ids::BIOS
        );
        assert_eq!(
            resolve_primary_media_slot(SystemId::NeoGeo, Path::new("smoke.neo")),
            neogeo_media_slots::CART
        );
        assert_eq!(
            resolve_primary_media_slot(SystemId::NeoGeo, Path::new("card.mem")),
            neogeo_media_slots::MEMCARD
        );
        assert_eq!(
            resolve_primary_media_slot(SystemId::NeoGeo, Path::new("backup.nv")),
            neogeo_media_slots::NVRAM
        );

        let engine = parse_cheat_specs(
            SystemId::NeoGeo,
            &[String::from("100100:99,100200:16:03E7,1:F810:8:55")],
        )
        .unwrap();
        assert_eq!(engine.table().entries().len(), 3);
    }

    #[cfg(feature = "sys-cps")]
    #[test]
    fn default_factory_creates_cps_with_config_media_and_cheats() {
        let factory = DefaultMachineFactory;
        let mut cfg = MachineLaunchConfig::new(SystemId::Cps, None);
        cfg.cps_board = Some(String::from("cps2"));
        cfg.cps_rotation = Some(String::from("tate-cw"));
        cfg.cps_tate_rotate_controls = Some(false);
        cfg.cps_players = Some(4);
        cfg.region = Some(String::from("jp"));
        cfg.cps_qsound_echo = Some(false);
        cfg.cps_dips = Some(String::from("0x12,0x34,0x56"));
        let machine = factory.create(&cfg).unwrap();
        assert_eq!(machine.descriptor().id, SystemId::Cps);
        let cps = machine.as_any().downcast_ref::<CpsMachine>().unwrap();
        assert_eq!(cps.config().board, CpsBoardProfile::Cps2);
        assert_eq!(cps.config().rotation, CpsRotation::TateCw);
        assert!(!cps.config().tate_rotate_controls);
        assert_eq!(cps.config().players, 4);
        assert_eq!(cps.config().region, CpsRegion::Jp);
        assert!(!cps.config().qsound_echo);
        assert_eq!(
            (cps.config().dip_a, cps.config().dip_b, cps.config().dip_c),
            (0x12, 0x34, 0x56)
        );

        let mut bad = MachineLaunchConfig::new(SystemId::Cps, None);
        bad.cps_players = Some(3);
        assert!(factory.create(&bad).is_err());

        assert_eq!(
            resolve_primary_media_slot(SystemId::Cps, Path::new("smoke.cps2")),
            cps_media_slots::ROMSET
        );
        assert_eq!(
            resolve_primary_media_slot(SystemId::Cps, Path::new("board.eep")),
            cps_media_slots::EEPROM
        );

        let engine = parse_cheat_specs(
            SystemId::Cps,
            &[String::from("FF0100:99,FF0200:16:CAFE,1:0010:8:55")],
        )
        .unwrap();
        assert_eq!(engine.table().entries().len(), 3);
    }

    #[cfg(feature = "sys-ws")]
    #[test]
    fn default_factory_creates_ws_with_config_firmware_media_and_cheats() {
        let factory = DefaultMachineFactory;
        let mut cfg = MachineLaunchConfig::new(SystemId::Ws, None);
        cfg.profile = Some(String::from("swancrystal"));
        cfg.ws_orientation = Some(String::from("vertical"));
        cfg.ws_auto_rotate_controls = Some(false);
        cfg.ws_lcd_color_correction = Some(false);
        cfg.ws_lcd_persistence = Some(true);
        cfg.ws_mono_palette = Some(String::from("amber"));
        let machine = factory.create(&cfg).unwrap();
        assert_eq!(machine.descriptor().id, SystemId::Ws);
        let ws = machine.as_any().downcast_ref::<WsMachine>().unwrap();
        assert_eq!(ws.config().model, WsModel::SwanCrystal);
        assert_eq!(ws.config().orientation, WsOrientation::Vertical);
        assert!(!ws.config().auto_rotate_controls);
        assert!(!ws.config().lcd_color_correction);
        assert!(ws.config().lcd_persistence);
        assert_eq!(ws.config().mono_palette, WsMonoPalette::Amber);

        let mut bad = MachineLaunchConfig::new(SystemId::Ws, None);
        bad.ws_orientation = Some(String::from("diagonal"));
        assert!(factory.create(&bad).is_err());

        assert_eq!(
            normalize_firmware_slot_id(SystemId::Ws, "ws-boot", Path::new("boot.rom")),
            ws_firmware_ids::WS_BOOT
        );
        assert_eq!(
            normalize_firmware_slot_id(SystemId::Ws, "bios", Path::new("boot.rom")),
            ws_firmware_ids::WS_BOOT
        );
        assert_eq!(
            resolve_primary_media_slot(SystemId::Ws, Path::new("smoke.wsc")),
            ws_media_slots::CART
        );
        assert_eq!(
            resolve_primary_media_slot(SystemId::Ws, Path::new("smoke.eep")),
            ws_media_slots::SRAM
        );

        let engine =
            parse_cheat_specs(SystemId::Ws, &[String::from("0100:42,SRAM:0010=5A")]).unwrap();
        assert_eq!(engine.table().entries().len(), 2);
    }

    #[cfg(feature = "sys-ngp")]
    #[test]
    fn default_factory_creates_ngp_with_config_firmware_media_and_cheats() {
        let factory = DefaultMachineFactory;
        let mut cfg = MachineLaunchConfig::new(SystemId::Ngp, None);
        cfg.profile = Some(String::from("mono"));
        cfg.ngp_language = Some(String::from("jp"));
        cfg.ngp_lcd_color_correction = Some(false);
        cfg.ngp_mono_palette = Some(String::from("k1ge-green"));
        cfg.ngp_bios_mode = Some(String::from("hle"));
        let machine = factory.create(&cfg).unwrap();
        assert_eq!(machine.descriptor().id, SystemId::Ngp);
        let ngp = machine.as_any().downcast_ref::<NgpMachine>().unwrap();
        assert_eq!(ngp.config().model, NgpModel::Mono);
        assert_eq!(ngp.config().language, NgpLanguage::Jp);
        assert!(!ngp.config().lcd_color_correction);
        assert_eq!(ngp.config().mono_palette, NgpMonoPalette::K1geGreen);
        assert_eq!(ngp.config().bios_mode, NgpBiosMode::Hle);

        let mut bad = MachineLaunchConfig::new(SystemId::Ngp, None);
        bad.ngp_language = Some(String::from("fr"));
        assert!(factory.create(&bad).is_err());

        assert_eq!(
            normalize_firmware_slot_id(SystemId::Ngp, "ngp-bios", Path::new("bios.rom")),
            ngp_firmware_ids::NGP_BIOS
        );
        assert_eq!(
            normalize_firmware_slot_id(SystemId::Ngp, "bios", Path::new("bios.rom")),
            ngp_firmware_ids::NGP_BIOS
        );
        assert_eq!(
            resolve_primary_media_slot(SystemId::Ngp, Path::new("smoke.ngc")),
            ngp_media_slots::CART
        );
        assert_eq!(
            resolve_primary_media_slot(SystemId::Ngp, Path::new("smoke.ngf")),
            ngp_media_slots::FLASH
        );

        let engine = parse_cheat_specs(
            SystemId::Ngp,
            &[String::from("004010:64,004012=0099,Z80:0004:2A")],
        )
        .unwrap();
        assert_eq!(engine.table().entries().len(), 3);
    }

    #[cfg(feature = "sys-vb")]
    #[test]
    fn default_factory_creates_vb_with_config_media_and_cheats() {
        let factory = DefaultMachineFactory;
        let mut cfg = MachineLaunchConfig::new(SystemId::Vb, None);
        cfg.vb_stereo_mode = Some(String::from("sbs-3d"));
        cfg.vb_eye_select = Some(String::from("right"));
        cfg.vb_anaglyph_ghosting = Some(20);
        cfg.vb_parallax_scale = Some(150);
        let machine = factory.create(&cfg).unwrap();
        assert_eq!(machine.descriptor().id, SystemId::Vb);
        let vb = machine.as_any().downcast_ref::<VbMachine>().unwrap();
        assert_eq!(vb.config().stereo_mode, VbStereoMode::SideBySide3d);
        assert_eq!(vb.config().eye_select, VbEyeSelect::Right);
        assert_eq!(vb.config().anaglyph_ghosting, 20);
        assert_eq!(vb.config().parallax_scale, 150);

        let mut bad = MachineLaunchConfig::new(SystemId::Vb, None);
        bad.vb_parallax_scale = Some(250);
        assert!(factory.create(&bad).is_err());

        assert_eq!(
            resolve_primary_media_slot(SystemId::Vb, Path::new("smoke.vb")),
            vb_media_slots::CART
        );
        assert_eq!(
            resolve_primary_media_slot(SystemId::Vb, Path::new("smoke.sav")),
            vb_media_slots::SRAM
        );

        let engine = parse_cheat_specs(
            SystemId::Vb,
            &[String::from("05000010:09,05000012=00FF,SRAM:0004:77")],
        )
        .unwrap();
        assert_eq!(engine.table().entries().len(), 3);
    }

    #[cfg(feature = "sys-dos")]
    #[test]
    fn default_factory_creates_dos_with_config_firmware_media_and_cheats() {
        let factory = DefaultMachineFactory;
        let mut cfg = MachineLaunchConfig::new(SystemId::Dos, None);
        cfg.profile = Some(String::from("pcat286"));
        cfg.dos_ram_mb = Some(4);
        cfg.dos_cga_composite = Some(true);
        let mut machine = factory.create(&cfg).unwrap();
        assert_eq!(machine.descriptor().id, SystemId::Dos);
        assert!(machine.inspector().is_some());
        let dos = downcast_dos(machine.as_ref()).unwrap();
        assert_eq!(dos.config().profile, DosProfile::PcAt286);
        assert_eq!(dos.config().ram_mb, 4);
        assert!(dos.config().cga_composite);

        let mut bad = MachineLaunchConfig::new(SystemId::Dos, None);
        bad.dos_ram_mb = Some(128);
        assert!(factory.create(&bad).is_err());

        assert_eq!(
            normalize_firmware_slot_id(SystemId::Dos, "dos-bios", Path::new("bios.rom")),
            dos_firmware_ids::BIOS
        );
        assert_eq!(
            normalize_firmware_slot_id(SystemId::Dos, "vgabios", Path::new("vga.rom")),
            dos_firmware_ids::VGABIOS
        );
        assert_eq!(
            resolve_primary_media_slot(SystemId::Dos, Path::new("game.com")),
            dos_media_slots::EXEC
        );
        assert_eq!(
            resolve_primary_media_slot(SystemId::Dos, Path::new("drivec.vhd")),
            dos_media_slots::HDD_C
        );

        let engine =
            parse_cheat_specs(SystemId::Dos, &[String::from("001000:42,RAM:001004=5A")]).unwrap();
        assert_eq!(engine.table().entries().len(), 2);
    }

    #[cfg(feature = "sys-fmtowns")]
    #[test]
    fn default_factory_creates_fmtowns_with_config_firmware_media_and_cheats() {
        let factory = DefaultMachineFactory;
        let mut cfg = MachineLaunchConfig::new(SystemId::FmTowns, None);
        cfg.profile = Some(String::from("fmtowns20"));
        cfg.fmtowns_ram_mb = Some(8);
        cfg.fmtowns_scanlines = Some(String::from("15khz"));
        let mut machine = factory.create(&cfg).unwrap();
        assert_eq!(machine.descriptor().id, SystemId::FmTowns);
        assert!(machine.inspector().is_some());
        let ft = downcast_fmtowns(machine.as_ref()).unwrap();
        assert_eq!(ft.config().profile, FmTownsProfile::FmTowns20);
        assert_eq!(ft.config().ram_mb, 8);
        assert_eq!(ft.config().scanline_mode, FmTownsScanlineMode::Khz15);

        let mut bad = MachineLaunchConfig::new(SystemId::FmTowns, None);
        bad.fmtowns_scanlines = Some(String::from("48khz"));
        assert!(factory.create(&bad).is_err());

        assert_eq!(
            normalize_firmware_slot_id(SystemId::FmTowns, "fmtowns-sys", Path::new("fmt_sys.rom")),
            fmtowns_firmware_ids::SYS
        );
        assert_eq!(
            normalize_firmware_slot_id(SystemId::FmTowns, "fnt", Path::new("fmt_fnt.rom")),
            fmtowns_firmware_ids::FNT
        );
        assert_eq!(
            resolve_primary_media_slot(SystemId::FmTowns, Path::new("disc.iso")),
            fmtowns_media_slots::CDROM
        );
        assert_eq!(
            resolve_primary_media_slot(SystemId::FmTowns, Path::new("scsi.hd0")),
            fmtowns_media_slots::HDD0
        );

        let engine = parse_cheat_specs(
            SystemId::FmTowns,
            &[String::from("020000:99,RAM:020004=1234")],
        )
        .unwrap();
        assert_eq!(engine.table().entries().len(), 2);
    }

    #[cfg(feature = "sys-mcd")]
    #[test]
    fn default_factory_creates_mcd_with_config_firmware_media_and_cheats() {
        let factory = DefaultMachineFactory;
        let mut cfg = MachineLaunchConfig::new(SystemId::Mcd, None);
        cfg.region = Some(String::from("eu"));
        cfg.mcd_pad_mode = Some(String::from("3-button"));
        cfg.mcd_deinterlace = Some(String::from("bob"));
        cfg.mcd_composite_blend = Some(true);
        cfg.mcd_bram_cart = Some(false);
        let mut machine = factory.create(&cfg).unwrap();
        assert_eq!(machine.descriptor().id, SystemId::Mcd);
        assert_eq!(machine.inspector().unwrap().cpu_count(), 3);
        let mcd = machine.as_any().downcast_ref::<McdMachine>().unwrap();
        assert_eq!(mcd.config().region, McdRegion::Eu);
        assert_eq!(mcd.config().pad_mode, McdPadMode::ThreeButton);
        assert!(mcd.config().video_options.deinterlace_bob);
        assert!(mcd.config().video_options.composite_blend);
        assert!(!mcd.config().bram_cart_enabled);

        let mut bad = MachineLaunchConfig::new(SystemId::Mcd, None);
        bad.mcd_deinterlace = Some(String::from("invalid"));
        assert!(factory.create(&bad).is_err());

        assert_eq!(
            normalize_firmware_slot_id(SystemId::Mcd, "mcd-bios-jp", Path::new("jp.bin")),
            mcd_firmware_ids::BIOS_JP
        );
        assert_eq!(
            normalize_firmware_slot_id(SystemId::Mcd, "eu", Path::new("eu.bin")),
            mcd_firmware_ids::BIOS_EU
        );
        assert_eq!(
            resolve_primary_media_slot(SystemId::Mcd, Path::new("disc.cue")),
            mcd_media_slots::DISC
        );
        assert_eq!(
            resolve_primary_media_slot(SystemId::Mcd, Path::new("mcd-bram-int.brm")),
            mcd_media_slots::BRAM_INTERNAL
        );
        assert_eq!(
            resolve_primary_media_slot(SystemId::Mcd, Path::new("mcd-bram-cart.brm")),
            mcd_media_slots::BRAM_CART
        );

        let engine = parse_cheat_specs(
            SystemId::Mcd,
            &[String::from("FF0020:09,PRG:006010:4E71,WORD:201000:CAFE")],
        )
        .unwrap();
        assert_eq!(engine.table().entries().len(), 3);
    }

    #[test]
    fn growable_memory_block_storage_truncate_shrinks_and_clears_buffer() {
        let mut store = GrowableMemoryBlockStorage::new(Vec::new());
        assert_eq!(store.len(), 0);
        assert!(store.is_empty());

        let initial: Vec<u8> = (0u8..48).collect();
        assert_eq!(store.write_at(0, &initial).unwrap(), 48);
        assert_eq!(store.len(), 48);
        assert!(store.is_dirty());
        store.flush().unwrap();
        assert!(!store.is_dirty());

        // Shrink buffer after shorter rewrite and verify stale trailing bytes are removed.
        let shorter = b"NGF1-SHORT";
        assert_eq!(store.write_at(0, shorter).unwrap(), shorter.len());
        store.truncate(shorter.len() as u64).unwrap();
        assert_eq!(store.len(), shorter.len() as u64);
        assert!(store.is_dirty());
        assert_eq!(store.read_all().unwrap(), shorter);
        store.flush().unwrap();
        assert!(!store.is_dirty());

        // Truncate to 0 clears the backing Vec and updates len().
        store.truncate(0).unwrap();
        assert_eq!(store.len(), 0);
        assert!(store.is_empty());
        assert!(store.is_dirty());
        assert!(store.read_all().unwrap().is_empty());
        store.flush().unwrap();
        assert!(!store.is_dirty());

        // Subsequent writes grow back cleanly from 0.
        assert_eq!(store.write_at(0, b"OK").unwrap(), 2);
        assert_eq!(store.len(), 2);
        assert_eq!(store.read_all().unwrap(), b"OK");
    }

    #[cfg(all(feature = "sys-dos", feature = "sys-fmtowns"))]
    #[test]
    fn mount_launch_assets_resets_dos_and_fmtowns_for_byo_bios_hdd_wcov_and_writable_fdds() {
        use wasmulator_core_api::Machine;
        use wasmulator_dos::{
            build_hle_bios_rom as build_dos_bios_rom, build_smoke_vga_mode13h_sb16_com,
            build_synthetic_smoke_fdd_image as build_dos_fdd,
            build_synthetic_smoke_hdd_image as build_dos_hdd,
        };
        use wasmulator_fmtowns::{
            build_hle_bios_rom as build_fmtowns_bios_rom, build_synthetic_floppy_bin,
            build_synthetic_scsi_hdi,
        };

        let dir =
            std::env::temp_dir().join(format!("wasmulator-cli-wh03d-wh07-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let factory = DefaultMachineFactory;

        // 1. WH-07 + WH-03d (DOS): BYO `dos-bios` + writable FDD_A boots directly at F000:FFF0.
        let dos_bios_path = dir.join("custom_dos_bios.bin");
        let mut custom_dos_bios = build_dos_bios_rom();
        // Custom reset vector at F000:FFF0: MOV AX, 0x1337; HLT
        custom_dos_bios[0xFFF0..0xFFF4].copy_from_slice(&[0xB8, 0x37, 0x13, 0xF4]);
        fs::write(&dos_bios_path, &custom_dos_bios).unwrap();

        let dos_fdd_path = dir.join("dos_rw.ima");
        fs::write(&dos_fdd_path, build_dos_fdd()).unwrap();

        let mut dos_bios_cfg = MachineLaunchConfig::new(SystemId::Dos, Some(dos_fdd_path.clone()));
        dos_bios_cfg.bios_slots = vec![(String::from("dos-bios"), dos_bios_path)];
        let mut dos_bios_m = factory.create(&dos_bios_cfg).unwrap();
        mount_launch_assets(&mut *dos_bios_m, &dos_bios_cfg).unwrap();
        {
            let dos = downcast_dos(dos_bios_m.as_ref()).unwrap();
            assert!(!dos.bus().storage.fdc.is_write_protected(0));
            let regs = dos_bios_m.inspector().unwrap().read_registers(0);
            let eip = regs.iter().find(|r| r.name == "EIP").unwrap().value;
            let cs = regs.iter().find(|r| r.name == "CS").unwrap().value;
            assert_eq!(cs, 0xF000, "BYO dos-bios must reset CS to 0xF000");
            assert_eq!(eip, 0xFFF0, "BYO dos-bios must reset EIP to 0xFFF0");
        }

        // 2. WH-07 (DOS): HDD_C + WCOV overlay boots overlaid MBR at 0000:7C00 after post-mount reset.
        let dos_hdd_path = dir.join("dos_base.vhd");
        let base_dos_hdd = build_dos_hdd();
        fs::write(&dos_hdd_path, &base_dos_hdd).unwrap();

        let mut seed_dos = DosMachine::new();
        seed_dos
            .mount_media(
                dos_media_slots::HDD_C,
                Box::new(MemoryBlockStorage::new_read_only(base_dos_hdd)),
            )
            .unwrap();
        let mut custom_mbr = [0u8; 512];
        // Distinct marker instructions: MOV AX, 0xBEEF; HLT
        custom_mbr[0..4].copy_from_slice(&[0xB8, 0xEF, 0xBE, 0xF4]);
        custom_mbr[510] = 0x55;
        custom_mbr[511] = 0xAA;
        seed_dos
            .bus_mut()
            .storage
            .hdd_write_lba(0, 1, &custom_mbr)
            .unwrap();
        let dos_wcov = seed_dos.export_cow_overlay(dos_media_slots::HDD_C);
        assert!(!dos_wcov.is_empty());
        let dos_wcov_path = cow_sidecar_path(&dos_hdd_path);
        fs::write(&dos_wcov_path, &dos_wcov).unwrap();

        let dos_hdd_cfg = MachineLaunchConfig::new(SystemId::Dos, Some(dos_hdd_path));
        let mut dos_hdd_m = factory.create(&dos_hdd_cfg).unwrap();
        mount_launch_assets(&mut *dos_hdd_m, &dos_hdd_cfg).unwrap();
        {
            let regs = dos_hdd_m.inspector().unwrap().read_registers(0);
            let cs = regs.iter().find(|r| r.name == "CS").unwrap().value;
            let eip = regs.iter().find(|r| r.name == "EIP").unwrap().value;
            assert_eq!(
                (cs, eip),
                (0x0000, 0x7C00),
                "DOS HDD+WCOV must boot MBR at 0000:7C00"
            );
            let mut mbr_probe = [0u8; 4];
            dos_hdd_m
                .inspector()
                .unwrap()
                .read_memory(0, 0x7C00, &mut mbr_probe);
            assert_eq!(
                mbr_probe,
                [0xB8, 0xEF, 0xBE, 0xF4],
                "DOS post-mount reset must load WCOV-overlaid MBR bytes into 0x7C00"
            );
        }

        // 3. WH-07 (DOS): Direct EXEC (slot 4) boot is preserved cleanly.
        let com_path = dir.join("direct_exec.com");
        fs::write(&com_path, build_smoke_vga_mode13h_sb16_com()).unwrap();
        let dos_exec_cfg = MachineLaunchConfig::new(SystemId::Dos, Some(com_path));
        let mut dos_exec_m = factory.create(&dos_exec_cfg).unwrap();
        mount_launch_assets(&mut *dos_exec_m, &dos_exec_cfg).unwrap();
        {
            let regs = dos_exec_m.inspector().unwrap().read_registers(0);
            let eip = regs.iter().find(|r| r.name == "EIP").unwrap().value;
            assert_eq!(
                eip, 0x0100,
                "DOS direct .com EXEC must preserve CS:0100 entry point"
            );
        }

        // 4. WH-07 + WH-03d (FM Towns): BYO `fmtowns-sys` + writable FDD0 resets cleanly to F000:FFF0.
        let ft_sys_path = dir.join("custom_fmt_sys.rom");
        fs::write(&ft_sys_path, build_fmtowns_bios_rom()).unwrap();
        let ft_fdd_path = dir.join("fmtowns_rw.fdi");
        fs::write(&ft_fdd_path, build_synthetic_floppy_bin()).unwrap();

        let mut ft_bios_cfg =
            MachineLaunchConfig::new(SystemId::FmTowns, Some(ft_fdd_path.clone()));
        ft_bios_cfg.bios_slots = vec![(String::from("fmtowns-sys"), ft_sys_path)];
        let mut ft_bios_m = factory.create(&ft_bios_cfg).unwrap();
        mount_launch_assets(&mut *ft_bios_m, &ft_bios_cfg).unwrap();
        {
            let ft = downcast_fmtowns(ft_bios_m.as_ref()).unwrap();
            assert!(ft.bus().storage.fdc.is_disk_mounted(0));
            assert!(
                !ft.bus().storage.fdc.is_write_protected(0),
                "CLI FM Towns FDD0 must mount writable (not write-protected)"
            );
            let regs = ft_bios_m.inspector().unwrap().read_registers(0);
            let cs = regs.iter().find(|r| r.name == "CS").unwrap().value;
            let eip = regs.iter().find(|r| r.name == "EIP").unwrap().value;
            assert_eq!(cs, 0xF000, "BYO fmtowns-sys must reset CS to 0xF000");
            assert_eq!(eip, 0xFFF0, "BYO fmtowns-sys must reset EIP to 0xFFF0");
        }

        // 5. WH-07 (FM Towns): SCSI HDD0 + WCOV overlay boots overlaid IPL4 sector at B000:0004.
        let ft_hdd_path = dir.join("towns_base.hd0");
        let base_ft_hdd = build_synthetic_scsi_hdi();
        fs::write(&ft_hdd_path, &base_ft_hdd).unwrap();

        let mut seed_ft = FmTownsMachine::new();
        seed_ft
            .mount_media(
                fmtowns_media_slots::HDD0,
                Box::new(MemoryBlockStorage::new_read_only(base_ft_hdd)),
            )
            .unwrap();
        let mut custom_ipl = [0u8; 512];
        custom_ipl[0..4].copy_from_slice(b"IPL4");
        custom_ipl[4..8].copy_from_slice(&[0xB8, 0xCA, 0xFE, 0xF4]);
        seed_ft
            .bus_mut()
            .storage
            .scsi
            .write_sectors(0, &custom_ipl)
            .unwrap();
        let ft_wcov = seed_ft.export_cow_overlay(fmtowns_media_slots::HDD0);
        assert!(!ft_wcov.is_empty());
        let ft_wcov_path = cow_sidecar_path(&ft_hdd_path);
        fs::write(&ft_wcov_path, &ft_wcov).unwrap();

        let ft_hdd_cfg = MachineLaunchConfig::new(SystemId::FmTowns, Some(ft_hdd_path));
        let mut ft_hdd_m = factory.create(&ft_hdd_cfg).unwrap();
        mount_launch_assets(&mut *ft_hdd_m, &ft_hdd_cfg).unwrap();
        {
            let regs = ft_hdd_m.inspector().unwrap().read_registers(0);
            let cs = regs.iter().find(|r| r.name == "CS").unwrap().value;
            let eip = regs.iter().find(|r| r.name == "EIP").unwrap().value;
            assert_eq!(
                (cs, eip),
                (0xB000, 0x0004),
                "FM Towns HDD0+WCOV with IPL4 must boot at B000:0004"
            );
            let mut ipl_probe = [0u8; 8];
            ft_hdd_m
                .inspector()
                .unwrap()
                .read_memory(0, 0x000B_0000, &mut ipl_probe);
            assert_eq!(
                &ipl_probe,
                &[b'I', b'P', b'L', b'4', 0xB8, 0xCA, 0xFE, 0xF4],
                "FM Towns post-mount reset must load WCOV-overlaid IPL4 sector into 0xB0000"
            );
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(feature = "sys-c64")]
    #[test]
    fn c64_cli_factory_mounts_writable_d64_easyflash_prg_and_firmware() {
        use wasmulator_c64::{
            build_smoke_prg, build_synthetic_d64, build_synthetic_easyflash_crt, C64SmokeScenario,
        };

        let dir =
            std::env::temp_dir().join(format!("wasmulator_cli_c64_factory_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let factory = DefaultMachineFactory;
        let d64_path = dir.join("work.d64");
        fs::write(&d64_path, build_synthetic_d64()).unwrap();

        let mut cfg = MachineLaunchConfig::new(SystemId::C64, Some(d64_path.clone()));
        cfg.region = Some(String::from("ntsc"));
        cfg.c64_sid_model = Some(String::from("8580"));
        cfg.c64_digi_boost = Some(true);
        cfg.c64_show_borders = Some(false);
        let mut m = factory.create(&cfg).unwrap();
        mount_launch_assets(&mut *m, &cfg).unwrap();
        {
            let c64 = m.as_any().downcast_ref::<C64Machine>().unwrap();
            assert_eq!(c64.config().region, C64Region::Ntsc);
            assert_eq!(c64.config().sid_model, SidModel::Mos8580);
            assert!(c64.config().digi_boost);
            assert!(!c64.config().show_borders);
            assert!(c64.bus().disk.is_mounted());
            assert!(
                !c64.bus().disk.write_protected,
                "CLI C64 .d64 must mount writable"
            );
        }

        // Direct .prg boot must NOT be wiped by post-mount Step 5 reset
        let prg_path = dir.join("smoke.prg");
        fs::write(
            &prg_path,
            build_smoke_prg(C64SmokeScenario::Pal6581Vic2Sprites),
        )
        .unwrap();
        let prg_cfg = MachineLaunchConfig::new(SystemId::C64, Some(prg_path));
        let mut prg_m = factory.create(&prg_cfg).unwrap();
        mount_launch_assets(&mut *prg_m, &prg_cfg).unwrap();
        assert!(prg_m
            .as_any()
            .downcast_ref::<C64Machine>()
            .unwrap()
            .bus()
            .prg
            .is_some());

        // EasyFlash .crt resolves to slot 4 and opens writable
        let ef_path = dir.join("easyflash.crt");
        fs::write(&ef_path, build_synthetic_easyflash_crt()).unwrap();
        assert_eq!(resolve_primary_media_slot(SystemId::C64, &ef_path), 4);
        assert_eq!(
            normalize_firmware_slot_id(SystemId::C64, "kernal", Path::new("kernal.rom")),
            "c64-kernal"
        );
        assert_eq!(
            normalize_firmware_slot_id(SystemId::C64, "1541", Path::new("dos1541.rom")),
            "c64-1541"
        );

        // WH-06: C64 `--save <path>` with a non-existent file succeeds cleanly without ENOENT
        // and acts as an EasyFlash overlay without clobbering the primary EasyFlash `.crt`.
        let new_prg_save = dir.join("nested").join("brand_new_prg_save.ef");
        let mut prg_save_cfg = MachineLaunchConfig::new(SystemId::C64, Some(dir.join("smoke.prg")));
        prg_save_cfg.c64_save_path = Some(new_prg_save.clone());
        let mut prg_save_m = factory.create(&prg_save_cfg).unwrap();
        mount_launch_assets(&mut *prg_save_m, &prg_save_cfg).unwrap();
        flush_c64_persistent_media(&mut *prg_save_m, &prg_save_cfg).unwrap();
        prg_save_m.flush_persistent_storage().unwrap();
        assert!(
            !new_prg_save.exists(),
            "clean PRG run with --save must not create a spurious 0-byte stub"
        );

        // Primary EasyFlash `.crt` + non-existent `--save overlay.ef`:
        // program flash -> flush creates overlay.ef while primary `.crt` stays byte-identical!
        let orig_ef_bytes = fs::read(&ef_path).unwrap();
        let ef_overlay = dir.join("saves").join("easyflash_overlay.ef");
        assert!(!ef_overlay.exists());

        let mut ef_cfg = MachineLaunchConfig::new(SystemId::C64, Some(ef_path.clone()));
        ef_cfg.c64_save_path = Some(ef_overlay.clone());
        let mut ef_m = factory.create(&ef_cfg).unwrap();
        mount_launch_assets(&mut *ef_m, &ef_cfg).unwrap();
        {
            let c64 = ef_m.as_any_mut().downcast_mut::<C64Machine>().unwrap();
            // Switch to Ultimax + bank 2 and program byte 0x42 at ROML $0010 via AM29F040 command
            c64.bus_mut().cart.write_io1(0x00, 2);
            c64.bus_mut().cart.write_io1(0x02, 0x05);
            c64.bus_mut().cart.write_roml(0x0555, 0xAA);
            c64.bus_mut().cart.write_roml(0x02AA, 0x55);
            c64.bus_mut().cart.write_roml(0x0555, 0xA0);
            c64.bus_mut().cart.write_roml(0x0010, 0x42);
            assert!(c64.media_slot_dirty(c64_media_slots::EASYFLASH));
        }
        flush_c64_persistent_media(&mut *ef_m, &ef_cfg).unwrap();
        ef_m.flush_persistent_storage().unwrap();

        assert!(
            ef_overlay.is_file(),
            "dirty EasyFlash writes must lazily create and populate --save overlay"
        );
        assert_eq!(
            fs::read(&ef_path).unwrap(),
            orig_ef_bytes,
            "primary EasyFlash .crt must remain untouched when --save overlay is used"
        );

        // Reloading with the same primary EasyFlash `.crt` + existing `--save overlay.ef` restores 0x42!
        let mut ef_reload = factory.create(&ef_cfg).unwrap();
        mount_launch_assets(&mut *ef_reload, &ef_cfg).unwrap();
        {
            let c64 = ef_reload.as_any_mut().downcast_mut::<C64Machine>().unwrap();
            c64.bus_mut().cart.write_io1(0x00, 2);
            assert_eq!(
                c64.bus().cart.read_roml(0x0010),
                0x42,
                "reloading with existing --save overlay must restore persisted EasyFlash byte"
            );
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(feature = "sys-amiga")]
    #[test]
    fn amiga_cli_factory_mounts_writable_adf_and_cow_hdf_with_persistence() {
        use wasmulator_amiga::{build_smoke_adf, build_smoke_hdf};

        let dir = std::env::temp_dir().join(format!(
            "wasmulator_cli_amiga_factory_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let factory = DefaultMachineFactory;
        let adf_path = dir.join("df0.adf");
        fs::write(
            &adf_path,
            build_smoke_adf(AmigaSmokeScenario::A500PalCopperBlitter),
        )
        .unwrap();
        let hdf_path = dir.join("wb.hdf");
        fs::write(&hdf_path, build_smoke_hdf(128)).unwrap();

        let mut cfg = MachineLaunchConfig::new(SystemId::Amiga, Some(adf_path));
        cfg.profile = Some(String::from("a1200"));
        cfg.region = Some(String::from("ntsc"));
        cfg.amiga_fast_ram_mb = Some(4);
        cfg.amiga_deinterlace = Some(String::from("bob"));
        cfg.amiga_audio_filter = Some(String::from("off"));
        cfg.amiga_stereo_sep = Some(85);
        cfg.amiga_floppy_turbo = Some(true);
        cfg.amiga_cd32_pad = Some(true);
        cfg.extra_media_slots
            .push((amiga_media_slots::HDF0, hdf_path));

        let mut m = factory.create(&cfg).unwrap();
        mount_launch_assets(&mut *m, &cfg).unwrap();
        {
            let amiga = m.as_any().downcast_ref::<AmigaMachine>().unwrap();
            assert_eq!(amiga.config().model, AmigaModel::Amiga1200);
            assert_eq!(amiga.config().region, AmigaRegion::Ntsc);
            assert_eq!(amiga.config().chip_ram_kb, 2048);
            assert_eq!(amiga.config().fast_ram_mb, 4);
            assert_eq!(amiga.config().deinterlace, AmigaDeinterlaceMode::Bob);
            assert_eq!(amiga.config().audio_filter, AmigaAudioFilterMode::Off);
            assert_eq!(amiga.config().stereo_separation, 85);
            assert!(amiga.config().floppy_turbo);
            assert!(amiga.config().cd32_pad);
            assert!(amiga.bus().floppy.drives[0].is_mounted());
            assert!(
                !amiga.bus().floppy.drives[0].write_protected,
                "CLI Amiga DF0 .adf must mount writable"
            );
            assert!(amiga.cow_stats_json().contains("\"mounted\":true"));
        }
        assert_eq!(
            normalize_firmware_slot_id(SystemId::Amiga, "kickstart", Path::new("kick31.rom")),
            "amiga-kickstart"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(all(feature = "sys-coleco", feature = "sys-atari", feature = "sys-lynx"))]
    #[test]
    fn phase21_cli_factory_creates_coleco_atari_lynx_and_normalizes_firmware() {
        let factory = DefaultMachineFactory;

        let mut coleco_cfg = MachineLaunchConfig::new(SystemId::Coleco, None);
        coleco_cfg.region = Some(String::from("pal"));
        coleco_cfg.coleco_sgm = Some(true);
        coleco_cfg.coleco_overscan_border = Some(true);
        coleco_cfg.coleco_controller = Some(String::from("super-action"));
        let mut coleco = factory.create(&coleco_cfg).unwrap();
        mount_launch_assets(&mut *coleco, &coleco_cfg).unwrap();
        let cm = coleco.as_any().downcast_ref::<ColecoMachine>().unwrap();
        assert_eq!(cm.config().region, ColecoRegion::Pal);
        assert!(cm.config().sgm);
        assert!(cm.config().overscan_border);
        assert_eq!(cm.config().controller, ColecoControllerMode::SuperAction);
        assert_eq!(
            normalize_firmware_slot_id(SystemId::Coleco, "bios", Path::new("os7.rom")),
            "coleco-bios"
        );

        let mut atari_cfg = MachineLaunchConfig::new(SystemId::Atari, None);
        atari_cfg.atari_model = Some(String::from("atari7800"));
        atari_cfg.region = Some(String::from("pal"));
        atari_cfg.atari_pokey = Some(String::from("0450"));
        atari_cfg.atari_controller = Some(String::from("proline"));
        let mut atari = factory.create(&atari_cfg).unwrap();
        mount_launch_assets(&mut *atari, &atari_cfg).unwrap();
        let am = atari.as_any().downcast_ref::<AtariMachine>().unwrap();
        assert_eq!(am.config().model, AtariModel::Atari7800);
        assert_eq!(am.config().region, AtariRegion::Pal);
        assert_eq!(am.config().pokey, AtariPokeyMode::Addr0450);
        assert_eq!(am.config().controller, AtariController::ProLine);
        assert_eq!(
            normalize_firmware_slot_id(SystemId::Atari, "bios", Path::new("7800.rom")),
            "a7800-bios"
        );

        let mut lynx_cfg = MachineLaunchConfig::new(SystemId::Lynx, None);
        lynx_cfg.lynx_model = Some(String::from("lynx1"));
        lynx_cfg.lynx_orientation = Some(String::from("left-90"));
        lynx_cfg.lynx_lcd_grid = Some(true);
        let mut lynx = factory.create(&lynx_cfg).unwrap();
        mount_launch_assets(&mut *lynx, &lynx_cfg).unwrap();
        let lm = lynx.as_any().downcast_ref::<LynxMachine>().unwrap();
        assert_eq!(lm.config().model, LynxModel::Lynx1);
        assert_eq!(lm.config().orientation, LynxOrientation::Left90);
        assert!(lm.config().lcd_grid);
        assert_eq!(
            normalize_firmware_slot_id(SystemId::Lynx, "boot", Path::new("lynxboot.img")),
            "lynx-boot"
        );
    }
}
