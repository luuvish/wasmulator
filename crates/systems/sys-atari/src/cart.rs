// SPDX-License-Identifier: MIT
//! Clean-room Atari 2600 & Atari 7800 cartridge bankswitching mappers, `.a78` v1–v4 header parser,
//! DPC / DPC+ coprocessors, Atari 7800 High Score Cart (4 KiB NVRAM), SaveKey / AtariVox
//! 24LC256 I²C EEPROM (32 KiB), and Copy-on-Write ROM cheat patching.

use serde::{Deserialize, Serialize};
use wasmulator_core_api::{BlockStorage, CoreError};

use crate::profile::{
    ActiveAtariHardware, AtariController, AtariPokeyMode, AtariRegion, ATARI_HSC_NVRAM_BYTES,
    ATARI_SAVEKEY_EEPROM_BYTES,
};

/// `.a78` header length in bytes (`128`).
pub const A78_HEADER_BYTES: usize = 128;
/// `.a78` ASCII magic at bytes `1..10`.
pub const A78_MAGIC: &[u8; 9] = b"ATARI7800";

/// Atari 2600 cartridge bankswitching mapper family.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Mapper2600 {
    Rom2K,
    #[default]
    Rom4K,
    /// 8 KiB (`$1FF8..=$1FF9`), optional 128B Superchip RAM (`$1000..=$107F` W / `$1080..=$10FF` R).
    F8 { superchip: bool },
    /// 16 KiB (`$1FF6..=$1FF9`), optional 128B Superchip RAM.
    F6 { superchip: bool },
    /// 32 KiB (`$1FF4..=$1FFB`), optional 128B Superchip RAM.
    F4 { superchip: bool },
    /// Activision 8 KiB (`JSR`/`RTS` stack monitor on `$01FE` D5 bit).
    Fe,
    /// Parker Bros 8 KiB (`8 × 1 KiB` slices, hotspots `$1FE0..=$1FF7`).
    E0,
    /// M-Network 16 KiB + 2 KiB RAM (`$1FE0..=$1FEB`).
    E7,
    /// Tigervision (`<= 512 KiB`, writes to `$0000..=$003F` switch 2 KiB lower bank).
    Bank3F,
    /// CBS RAM Plus 12 KiB + 256B RAM (`$1FF8..=$1FFA`).
    Fa,
    /// UA Ltd 8 KiB (hotspots `$0220` / `$0240`).
    Ua,
    /// Pitfall II / DPC (8 KiB ROM + 2 KiB display data + 8 fetchers + 3-voice music).
    Dpc,
    /// DPC+ (6 × 4 KiB ROM + 4 KiB display RAM + 1 KiB freq RAM + 8 standard & 8 fractional
    /// data fetchers + 3-voice music fetcher + 32-bit RNG).
    DpcPlus,
}

/// Atari 7800 cartridge mapper family parsed from `.a78` v1–v4 header.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Mapper7800 {
    /// Flat unbanked 16 KiB / 32 KiB / 48 KiB ROM.
    #[default]
    Flat,
    /// Linear unbanked ROM with optional `.a78` v4 Bankset / `$4000` RAM expansion.
    Linear {
        ram_4000: bool,
        mirror_ram: bool,
        banked_ram_4000: bool,
        bankset: bool,
    },
    /// SuperGame 16 KiB bankswitched (`$8000..=$BFFF` switchable, `$C000..=$FFFF` fixed last bank,
    /// optional 16 KiB RAM, 8 KiB mirrored RAM, 32 KiB banked RAM, Bank 6, or fixed ROM at `$4000..=$7FFF`).
    SuperGame {
        ram_4000: bool,
        mirror_ram: bool,
        rom_4000: bool,
        bank6_4000: bool,
        banked_ram_4000: bool,
        bankset: bool,
    },
    /// Absolute 64 KiB (write to `$8000` switches 16 KiB bank 0/1 at `$4000..=$7FFF`).
    Absolute,
    /// Activision 128 KiB (`$FF80..=$FF87` switches 16 KiB bank at `$A000..=$DFFF`, fixed halves of
    /// Banks 6 & 7 mapped at `$4000..=$9FFF` and `$E000..=$FFFF`).
    Activision,
}

/// Parsed `.a78` v1–v4 cartridge header metadata.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct A78Header {
    pub version: u8,
    pub title: String,
    pub rom_size: u32,
    pub cart_type: u16,
    pub controller_p1: u8,
    pub controller_p2: u8,
    pub is_pal: bool,
    pub artifact_composite: bool,
    pub has_hsc: bool,
    pub has_savekey: bool,
    pub pokey_addr: AtariPokeyMode,
    pub mapper: Mapper7800,
}

impl A78Header {
    /// Attempts to parse a 128-byte `.a78` v1–v4 header. Returns `None` if magic does not match.
    pub fn parse(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < A78_HEADER_BYTES || &bytes[1..10] != A78_MAGIC {
            return None;
        }
        let version = bytes[0];
        let title_bytes = &bytes[17..49];
        let end = title_bytes
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(title_bytes.len());
        let title = String::from_utf8_lossy(&title_bytes[..end])
            .trim()
            .to_string();
        let rom_size = u32::from_be_bytes([bytes[49], bytes[50], bytes[51], bytes[52]]);
        let cart_type = u16::from_be_bytes([bytes[53], bytes[54]]);
        let controller_p1 = bytes[55];
        let controller_p2 = bytes[56];
        let tv_type = bytes[57];
        let save_dev = bytes[58];

        let (pokey_addr, mapper) = if version >= 4 {
            // Official `.a78` v4 specification (bytes 64..67):
            // - byte 64: mapper (`0=Linear, 1=SuperGame, 2=Activision, 3=Absolute, 4=Souper`)
            // - byte 65: mapper options (bit 7 = Bankset ROM; low bits = $4000 option)
            // - bytes 66..67 (BE): audio (bits 0..2: 2/3=@450, 5=@4000)
            let v4_mapper = bytes[64];
            let v4_opts = bytes[65];
            let v4_audio = u16::from_be_bytes([bytes[66], bytes[67]]);
            let bankset = (v4_opts & 0x80) != 0;

            let pokey = match v4_audio & 0x07 {
                2 | 3 => AtariPokeyMode::Addr0450,
                5 => AtariPokeyMode::Addr4000,
                _ => {
                    // Fallback to v3 compatibility bits if v4 audio field was left 0
                    if v4_audio == 0 {
                        if (cart_type & 0x0040) != 0 {
                            AtariPokeyMode::Addr0450
                        } else if (cart_type & 0x0001) != 0 {
                            AtariPokeyMode::Addr4000
                        } else {
                            AtariPokeyMode::Off
                        }
                    } else {
                        AtariPokeyMode::Off
                    }
                }
            };

            let map = match v4_mapper {
                0 => {
                    let opt = v4_opts & 0x03;
                    let ram_4000 = opt == 1;
                    let mirror_ram = opt == 2;
                    let banked_ram_4000 = opt == 3;
                    if !bankset && !ram_4000 && !mirror_ram && !banked_ram_4000 {
                        Mapper7800::Flat
                    } else {
                        Mapper7800::Linear {
                            ram_4000,
                            mirror_ram,
                            banked_ram_4000,
                            bankset,
                        }
                    }
                }
                1 => {
                    let opt = v4_opts & 0x07;
                    Mapper7800::SuperGame {
                        ram_4000: opt == 1,
                        mirror_ram: opt == 2,
                        banked_ram_4000: opt == 3 || opt == 6,
                        rom_4000: opt == 4,
                        bank6_4000: opt == 5,
                        bankset,
                    }
                }
                2 => Mapper7800::Activision,
                3 => Mapper7800::Absolute,
                _ => Mapper7800::SuperGame {
                    ram_4000: false,
                    mirror_ram: false,
                    rom_4000: false,
                    bank6_4000: false,
                    banked_ram_4000: false,
                    bankset,
                },
            };
            (pokey, map)
        } else {
            let pokey_4000 = (cart_type & 0x0001) != 0;
            let supergame = (cart_type & 0x0002) != 0;
            let ram_4000 = (cart_type & 0x0004) != 0;
            let rom_4000 = (cart_type & 0x0008) != 0;
            let bank6_4000 = (cart_type & 0x0010) != 0;
            let banked_ram_4000 = (cart_type & 0x0020) != 0;
            let pokey_0450 = (cart_type & 0x0040) != 0;
            let mirror_ram = (cart_type & 0x0080) != 0;
            let activision = (cart_type & 0x0100) != 0;
            let absolute = (cart_type & 0x0200) != 0;
            let bankset = (cart_type & 0x2000) != 0;

            let pokey = if pokey_0450 {
                AtariPokeyMode::Addr0450
            } else if pokey_4000 {
                AtariPokeyMode::Addr4000
            } else {
                AtariPokeyMode::Off
            };

            let map = if activision {
                Mapper7800::Activision
            } else if absolute {
                Mapper7800::Absolute
            } else if supergame
                || ram_4000
                || rom_4000
                || bank6_4000
                || banked_ram_4000
                || mirror_ram
                || bankset
                || rom_size > 49_152
            {
                Mapper7800::SuperGame {
                    ram_4000,
                    mirror_ram,
                    rom_4000,
                    bank6_4000,
                    banked_ram_4000,
                    bankset,
                }
            } else {
                Mapper7800::Flat
            };
            (pokey, map)
        };

        Some(Self {
            version,
            title,
            rom_size,
            cart_type,
            controller_p1,
            controller_p2,
            is_pal: (tv_type & 0x01) != 0,
            artifact_composite: (tv_type & 0x02) != 0,
            has_hsc: (save_dev & 0x01) != 0,
            has_savekey: (save_dev & 0x02) != 0 || controller_p2 == 10,
            pokey_addr,
            mapper,
        })
    }

    /// Builds a valid 128-byte `.a78` v3 header for clean-room synthetic smoke ROMs and tests.
    pub fn encode_v3(
        title: &str,
        rom_size: u32,
        cart_type: u16,
        is_pal: bool,
        has_hsc: bool,
        has_savekey: bool,
    ) -> [u8; A78_HEADER_BYTES] {
        let mut hdr = [0u8; A78_HEADER_BYTES];
        hdr[0] = 3; // v3
        hdr[1..10].copy_from_slice(A78_MAGIC);
        let tb = title.as_bytes();
        let n = tb.len().min(32);
        hdr[17..17 + n].copy_from_slice(&tb[..n]);
        hdr[49..53].copy_from_slice(&rom_size.to_be_bytes());
        hdr[53..55].copy_from_slice(&cart_type.to_be_bytes());
        hdr[55] = 1; // ProLine Joystick P1
        hdr[56] = if has_savekey { 10 } else { 1 };
        hdr[57] = u8::from(is_pal);
        hdr[58] = u8::from(has_hsc) | (u8::from(has_savekey) << 1);
        hdr[100..124].copy_from_slice(b"ACTUAL CART DATA STARTS ");
        hdr[124..128].copy_from_slice(b"HERE");
        hdr
    }
}

/// DPC / DPC+ coprocessor state (8 standard fetchers + 8 fractional fetchers + 3-voice music + RNG).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DpcState {
    pub counters: [u16; 8],
    pub tops: [u8; 8],
    pub bots: [u8; 8],
    pub flags: [u8; 8],
    pub music_mode: [bool; 3],
    /// DPC+ 8 fractional data fetchers (12.8 fixed-point: bits 8..19 = address, bits 0..7 = frac).
    pub frac_counters: [u32; 8],
    pub frac_increments: [u8; 8],
    /// DPC+ 3-voice 32-bit phase-accumulator music oscillator counters & wave pointers.
    pub music_phase: [u32; 3],
    pub music_freq: [u32; 3],
    pub music_wave: [u16; 3],
    pub fast_fetch: bool,
    pub fast_fetch_armed: bool,
    pub rng8: u8,
    pub rng32: u32,
    pub music_accum: u32,
}

impl Default for DpcState {
    fn default() -> Self {
        Self::new()
    }
}

impl DpcState {
    pub fn new() -> Self {
        Self {
            counters: [0; 8],
            tops: [0; 8],
            bots: [0; 8],
            flags: [0; 8],
            music_mode: [false; 3],
            frac_counters: [0; 8],
            frac_increments: [0; 8],
            music_phase: [0; 3],
            music_freq: [0; 3],
            music_wave: [0; 3],
            fast_fetch: false,
            fast_fetch_armed: false,
            rng8: 0x01,
            rng32: 0x2B43_5044, // "DPC+" seed
            music_accum: 0,
        }
    }

    pub fn reset(&mut self) {
        *self = Self::new();
    }

    #[inline]
    pub fn next_rng8(&mut self) -> u8 {
        let bit = ((self.rng8 >> 7) ^ (self.rng8 >> 5) ^ (self.rng8 >> 4) ^ (self.rng8 >> 3)) & 1;
        self.rng8 = (self.rng8 << 1) | bit;
        if self.rng8 == 0 {
            self.rng8 = 1;
        }
        self.rng8
    }

    #[inline]
    pub fn next_rng32(&mut self) -> u32 {
        // Galois LFSR (maximal 32-bit)
        let lsb = self.rng32 & 1;
        self.rng32 >>= 1;
        if lsb != 0 {
            self.rng32 ^= 0x8020_0003;
        }
        if self.rng32 == 0 {
            self.rng32 = 0x2B43_5044;
        }
        self.rng32
    }

    /// Exact algebraic inverse of [`Self::next_rng32`] (`DPC+` `RANDOM0PRIOR` at `$1001`).
    #[inline]
    pub fn prior_rng32(&mut self) -> u32 {
        let msb = (self.rng32 >> 31) & 1;
        if msb != 0 {
            self.rng32 ^= 0x8020_0003;
        }
        self.rng32 = (self.rng32 << 1) | msb;
        if self.rng32 == 0 {
            self.rng32 = 0x2B43_5044;
        }
        self.rng32
    }

    /// Clocks DPC / DPC+ 3-voice music fetchers (at ~20 kHz, i.e., every ~60 CPU cycles).
    #[inline]
    pub fn tick_cpu_cycle(&mut self, is_plus: bool) {
        self.music_accum += 1;
        if self.music_accum < 60 {
            return;
        }
        self.music_accum -= 60;
        if is_plus {
            for v in 0..3 {
                self.music_phase[v] = self.music_phase[v].wrapping_add(self.music_freq[v]);
            }
        } else {
            for v in 0..3 {
                if self.music_mode[v] {
                    let df = v + 5;
                    let low = (self.counters[df] & 0xFF) as u8;
                    if low == self.tops[df] {
                        self.flags[df] = 0xFF;
                    }
                    if low == self.bots[df] {
                        self.flags[df] = 0x00;
                    }
                    // Real DPC music oscillators reload low byte from tops[df] on underflow -> ~20 kHz / (tops + 1)
                    let next_low = if low == 0 { self.tops[df] } else { low - 1 };
                    self.counters[df] = (self.counters[df] & 0x0700) | u16::from(next_low);
                }
            }
        }
    }

    /// Computes 4-bit DPC classic 3-voice mixed music sample (`0..=15`) for `DF0..DF7` music mode.
    #[inline]
    pub fn dpc_music_amplitude(&self) -> u8 {
        const WEIGHTS: [u8; 3] = [4, 5, 6];
        let mut amp = 0u8;
        for (v, &weight) in WEIGHTS.iter().enumerate() {
            if self.music_mode[v] && self.flags[v + 5] != 0 {
                amp += weight;
            }
        }
        amp & 0x0F
    }

    /// Computes 4-bit DPC+ 3-voice wavetable mixed sample (`0..=15`) from display RAM.
    #[inline]
    pub fn dpc_plus_music_amplitude(&self, display_ram: &[u8]) -> u8 {
        let mut sum = 0u16;
        for v in 0..3 {
            let step = ((self.music_phase[v] >> 27) & 0x1F) as usize;
            let addr = (usize::from(self.music_wave[v]) + step) & 0x0FFF;
            let sample = display_ram.get(addr).copied().unwrap_or(0) & 0x0F;
            sum += u16::from(sample);
        }
        ((sum / 3) & 0x0F) as u8
    }
}

/// Clean-room 24LC256 `32 KiB` I²C EEPROM state machine for Atari SaveKey / AtariVox
/// attached to Right Controller Port (`SWCHA` lower nibble: bit 2 = SDA, bit 3 = SCL).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SaveKeyI2cState {
    pub prev_sda: bool,
    pub prev_scl: bool,
    pub sda_out: bool,
    pub phase: u8, // 0=Idle, 1=DevAddr, 2=AddrHi, 3=AddrLo, 4=WriteData, 5=ReadData
    pub bit_count: u8,
    pub shift_reg: u8,
    pub addr_ptr: u16,
    pub ack_bit: bool,
    pub write_page_dirty: bool,
}

impl Default for SaveKeyI2cState {
    fn default() -> Self {
        Self {
            prev_sda: true,
            prev_scl: true,
            sda_out: true,
            phase: 0,
            bit_count: 0,
            shift_reg: 0,
            addr_ptr: 0,
            ack_bit: false,
            write_page_dirty: false,
        }
    }
}

/// Atari SaveKey / AtariVox 32 KiB I²C EEPROM device with optional host [`BlockStorage`] backing.
pub struct SaveKeyEeprom {
    pub data: Box<[u8; ATARI_SAVEKEY_EEPROM_BYTES]>,
    pub state: SaveKeyI2cState,
    pub dirty: bool,
    pub mounted: bool,
    backing: Option<Box<dyn BlockStorage>>,
}

impl Default for SaveKeyEeprom {
    fn default() -> Self {
        Self::new()
    }
}

impl SaveKeyEeprom {
    pub fn new() -> Self {
        Self {
            data: Box::new([0xFFu8; ATARI_SAVEKEY_EEPROM_BYTES]),
            state: SaveKeyI2cState::default(),
            dirty: false,
            mounted: false,
            backing: None,
        }
    }

    pub fn reset_bus(&mut self) {
        self.state = SaveKeyI2cState::default();
    }

    pub fn load_storage(&mut self, bytes: &[u8], backing: Option<Box<dyn BlockStorage>>) {
        self.data.fill(0xFF);
        let n = bytes.len().min(ATARI_SAVEKEY_EEPROM_BYTES);
        self.data[..n].copy_from_slice(&bytes[..n]);
        self.backing = backing;
        self.mounted = true;
        self.dirty = false;
        self.state = SaveKeyI2cState::default();
    }

    pub fn eject(&mut self) {
        self.data.fill(0xFF);
        self.backing = None;
        self.mounted = false;
        self.dirty = false;
        self.state = SaveKeyI2cState::default();
    }

    pub fn flush(&mut self) -> Result<(), CoreError> {
        if !self.dirty {
            return Ok(());
        }
        if let Some(storage) = self.backing.as_mut() {
            if storage.is_writable() {
                storage.write_at(0, &self.data[..])?;
                storage.flush()?;
            }
        }
        self.dirty = false;
        Ok(())
    }

    /// Drives the I²C bus from `SWCHA` Port B pins (`sda` = bit 2, `scl` = bit 3) and returns the
    /// EEPROM's open-drain `SDA` level (`false` = pulled low for ACK / data 0, `true` = released).
    pub fn update_lines(&mut self, sda_in: bool, scl_in: bool) -> bool {
        let s = &mut self.state;

        // START condition: SCL high, SDA falling (1 -> 0)
        if scl_in && s.prev_scl && s.prev_sda && !sda_in {
            s.phase = 1; // DevAddr
            s.bit_count = 0;
            s.shift_reg = 0;
            s.sda_out = true;
            s.ack_bit = false;
            s.prev_sda = sda_in;
            s.prev_scl = scl_in;
            return s.sda_out;
        }

        // STOP condition: SCL high, SDA rising (0 -> 1)
        if scl_in && s.prev_scl && !s.prev_sda && sda_in {
            s.phase = 0; // Idle
            s.bit_count = 0;
            s.sda_out = true;
            s.ack_bit = false;
            s.prev_sda = sda_in;
            s.prev_scl = scl_in;
            return s.sda_out;
        }

        // Clock rising edge: sample incoming bit / ACK
        if scl_in && !s.prev_scl {
            match s.phase {
                1..=4 => {
                    if s.bit_count < 8 {
                        s.shift_reg = (s.shift_reg << 1) | u8::from(sda_in);
                        s.bit_count += 1;
                    } else {
                        // 9th clock ACK complete; advance state on next falling edge
                        s.bit_count = 9;
                    }
                }
                5 => {
                    // Master reading byte
                    if s.bit_count < 8 {
                        s.bit_count += 1;
                    } else {
                        // 9th clock: master sends ACK (sda=0) to continue reading or NACK (sda=1)
                        if sda_in {
                            s.phase = 0; // NACK stops sequential read
                        } else {
                            s.addr_ptr = (s.addr_ptr.wrapping_add(1)) & 0x7FFF;
                            s.shift_reg = self.data[usize::from(s.addr_ptr)];
                            s.bit_count = 0;
                        }
                    }
                }
                _ => {}
            }
        }

        // Clock falling edge: drive ACK or next outgoing read bit
        if !scl_in && s.prev_scl {
            match s.phase {
                1 => {
                    if s.bit_count == 8 {
                        // Check 24LC256 device address 0xA0 (write) or 0xA1 (read)
                        if (s.shift_reg & 0xFE) == 0xA0 {
                            s.sda_out = false; // ACK
                            s.ack_bit = true;
                        } else {
                            s.sda_out = true; // NACK
                            s.phase = 0;
                        }
                    } else if s.bit_count >= 9 {
                        s.sda_out = true;
                        s.bit_count = 0;
                        if (s.shift_reg & 0x01) != 0 {
                            // Read mode
                            s.phase = 5;
                            s.shift_reg = self.data[usize::from(s.addr_ptr & 0x7FFF)];
                            s.sda_out = (s.shift_reg & 0x80) != 0;
                        } else {
                            // Write mode -> expect Address High byte
                            s.phase = 2;
                        }
                        s.shift_reg = 0;
                    }
                }
                2 => {
                    if s.bit_count == 8 {
                        s.addr_ptr = (u16::from(s.shift_reg) << 8) & 0x7F00;
                        s.sda_out = false; // ACK
                    } else if s.bit_count >= 9 {
                        s.sda_out = true;
                        s.bit_count = 0;
                        s.shift_reg = 0;
                        s.phase = 3; // Address Low byte
                    }
                }
                3 => {
                    if s.bit_count == 8 {
                        s.addr_ptr = (s.addr_ptr & 0x7F00) | u16::from(s.shift_reg);
                        s.sda_out = false; // ACK
                    } else if s.bit_count >= 9 {
                        s.sda_out = true;
                        s.bit_count = 0;
                        s.shift_reg = 0;
                        s.phase = 4; // Write Data
                    }
                }
                4 => {
                    if s.bit_count == 8 {
                        let idx = usize::from(s.addr_ptr & 0x7FFF);
                        self.data[idx] = s.shift_reg;
                        self.dirty = true;
                        // 24LC256 64-byte page wrap
                        let page = s.addr_ptr & 0x7FC0;
                        let off = (s.addr_ptr.wrapping_add(1)) & 0x003F;
                        s.addr_ptr = page | off;
                        s.sda_out = false; // ACK
                    } else if s.bit_count >= 9 {
                        s.sda_out = true;
                        s.bit_count = 0;
                        s.shift_reg = 0;
                    }
                }
                5 => {
                    if s.bit_count < 8 {
                        let bit_idx = 7 - s.bit_count;
                        let byte = self.data[usize::from(s.addr_ptr & 0x7FFF)];
                        s.sda_out = ((byte >> bit_idx) & 1) != 0;
                    } else {
                        // Release SDA so master can drive ACK/NACK on 9th clock
                        s.sda_out = true;
                    }
                }
                _ => {
                    s.sda_out = true;
                }
            }
        }

        s.prev_sda = sda_in;
        s.prev_scl = scl_in;
        s.sda_out
    }
}

/// Atari 7800 High Score Cart (`4 KiB` battery-backed NVRAM + clean-room HSC BIOS stub).
pub struct HighScoreCart {
    pub nvram: Box<[u8; ATARI_HSC_NVRAM_BYTES]>,
    pub dirty: bool,
    pub mounted: bool,
    backing: Option<Box<dyn BlockStorage>>,
}

impl Default for HighScoreCart {
    fn default() -> Self {
        Self::new()
    }
}

impl HighScoreCart {
    pub fn new() -> Self {
        Self {
            nvram: Box::new([0xFFu8; ATARI_HSC_NVRAM_BYTES]),
            dirty: false,
            mounted: false,
            backing: None,
        }
    }

    pub fn load_storage(&mut self, bytes: &[u8], backing: Option<Box<dyn BlockStorage>>) {
        self.nvram.fill(0xFF);
        let n = bytes.len().min(ATARI_HSC_NVRAM_BYTES);
        self.nvram[..n].copy_from_slice(&bytes[..n]);
        self.backing = backing;
        self.mounted = true;
        self.dirty = false;
    }

    pub fn eject(&mut self) {
        self.nvram.fill(0xFF);
        self.backing = None;
        self.mounted = false;
        self.dirty = false;
    }

    pub fn flush(&mut self) -> Result<(), CoreError> {
        if !self.dirty {
            return Ok(());
        }
        if let Some(storage) = self.backing.as_mut() {
            if storage.is_writable() {
                storage.write_at(0, &self.nvram[..])?;
                storage.flush()?;
            }
        }
        self.dirty = false;
        Ok(())
    }

    /// Reads High Score Cart 2 KiB battery SRAM (`$1000..=$17FF`) or clean-room read-only
    /// 4 KiB HSC ROM stub (`$3000..=$3FFF`) with standard public jump vectors:
    /// - `$3FF7` (`HSCATRACT`) -> `JMP $3000` (`RTS`)
    /// - `$3FFA` (`HSCSTAT`)   -> `JMP $3004` (`LDA #$FF; RTS`, negative flag = no table found)
    /// - `$3FFD` (`HSCENTER`)  -> `JMP $3000` (`RTS`).
    #[inline]
    pub fn read(&self, addr: u16) -> u8 {
        match addr {
            0x1000..=0x17FF => self.nvram[usize::from(addr - 0x1000)],
            // Clean-room read-only HSC ROM stub across $3000..=$3FFF
            0x3004 => 0xA9, // LDA #$FF (HSCSTAT: A=$FF, N=1 -> table not found)
            0x3005 => 0xFF,
            0x3FF7 | 0x3FFD => 0x4C, // JMP $3000 (HSCATRACT / HSCENTER -> RTS)
            0x3FF8 | 0x3FFE => 0x00,
            0x3FF9 | 0x3FFF => 0x30,
            0x3FFA => 0x4C, // JMP $3004 (HSCSTAT -> LDA #$FF; RTS)
            0x3FFB => 0x04,
            0x3FFC => 0x30,
            0x3000..=0x3FFF => 0x60, // Read-only RTS fill (includes $3000 & $3006; never exposes NVRAM)
            _ => 0xFF,
        }
    }

    #[inline]
    pub fn write(&mut self, addr: u16, val: u8) -> bool {
        match addr {
            0x1000..=0x17FF => {
                self.nvram[usize::from(addr - 0x1000)] = val;
                self.dirty = true;
                true
            }
            // $3000..=$3FFF is read-only HSC ROM on real Atari 7800 High Score Cart
            _ => false,
        }
    }
}

/// Copy-on-Write ROM cheat patch entry applied transparently on cartridge ROM reads.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RomCheatPatch {
    pub addr: u32,
    pub value: u8,
    pub compare: Option<u8>,
}

/// Serializable SaveState snapshot of [`AtariCartridge`] banking & coprocessor registers.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CartridgeState {
    pub hardware: ActiveAtariHardware,
    pub mapper_2600: Mapper2600,
    pub mapper_7800: Mapper7800,
    pub bank: u8,
    pub e0_banks: [u8; 3],
    pub e7_ram_mode: bool,
    pub e7_ram_bank: u8,
    pub fe_last_stack_access: bool,
    pub ram_bank_7800: u8,
    pub dpc: DpcState,
    pub dpc_plus_freq_ram: Vec<u8>,
}

/// Unified Atari 2600 & Atari 7800 cartridge subsystem.
#[derive(Clone, Debug)]
pub struct AtariCartridge {
    pub mounted: bool,
    pub hardware: ActiveAtariHardware,
    pub detected_region: Option<AtariRegion>,
    pub detected_controller: Option<AtariController>,
    pub detected_pokey: AtariPokeyMode,
    pub detected_hsc: bool,
    pub detected_savekey: bool,
    pub detected_artifact: bool,
    pub a78_header: Option<A78Header>,
    pub mapper_2600: Mapper2600,
    pub mapper_7800: Mapper7800,

    /// Raw ROM data (stripped of 128B `.a78` header when present).
    pub rom: Vec<u8>,
    /// CoW patched ROM overlay (only allocated when `ROM:` cheats are active).
    patched_rom: Option<Vec<u8>>,
    /// 2600 on-cart RAM (up to 2 KiB for E7 / 256B FA / 128B Superchip).
    pub ram_2600: Box<[u8; 2048]>,
    /// 32 KiB Cartridge Expansion RAM (7800 SuperGame 16K/32K banked/8K mirrored EXRAM,
    /// or 2600 DPC+ 4 KiB display RAM in `[..4096]`).
    pub exram: Box<[u8; 32768]>,
    /// DPC+ 1 KiB frequency RAM.
    pub dpc_plus_freq_ram: Box<[u8; 1024]>,

    pub bank: u8,
    pub e0_banks: [u8; 3],
    pub e7_ram_mode: bool,
    pub e7_ram_bank: u8,
    pub fe_last_stack_access: bool,
    pub ram_bank_7800: u8,
    pub dpc: DpcState,
}

impl Default for AtariCartridge {
    fn default() -> Self {
        Self::empty()
    }
}

impl AtariCartridge {
    pub fn empty() -> Self {
        Self {
            mounted: false,
            hardware: ActiveAtariHardware::Atari2600,
            detected_region: None,
            detected_controller: None,
            detected_pokey: AtariPokeyMode::Off,
            detected_hsc: false,
            detected_savekey: false,
            detected_artifact: false,
            a78_header: None,
            mapper_2600: Mapper2600::Rom4K,
            mapper_7800: Mapper7800::Flat,
            rom: Vec::new(),
            patched_rom: None,
            ram_2600: Box::new([0u8; 2048]),
            exram: Box::new([0u8; 32768]),
            dpc_plus_freq_ram: Box::new([0u8; 1024]),
            bank: 0,
            e0_banks: [0, 1, 2],
            e7_ram_mode: false,
            e7_ram_bank: 0,
            fe_last_stack_access: false,
            ram_bank_7800: 0,
            dpc: DpcState::new(),
        }
    }

    /// Loads a `.a26`, `.a78`, or `.bin` cartridge image with automatic console & mapper detection.
    pub fn load(&mut self, bytes: &[u8]) -> Result<(), CoreError> {
        if bytes.is_empty() {
            return Err(CoreError::InvalidMedia(String::from(
                "empty Atari cartridge image",
            )));
        }

        self.reset_state(true);
        self.patched_rom = None;

        if let Some(hdr) = A78Header::parse(bytes) {
            let rom_slice = &bytes[A78_HEADER_BYTES..];
            if rom_slice.is_empty() {
                return Err(CoreError::InvalidMedia(String::from(
                    ".a78 header has zero ROM payload bytes",
                )));
            }
            self.mounted = true;
            self.hardware = ActiveAtariHardware::Atari7800;
            self.detected_region = Some(if hdr.is_pal {
                AtariRegion::Pal
            } else {
                AtariRegion::Ntsc
            });
            self.detected_controller = match hdr.controller_p1 {
                3 => Some(AtariController::Paddle),
                5 => Some(AtariController::Joystick),
                _ => Some(AtariController::ProLine),
            };
            self.detected_pokey = hdr.pokey_addr;
            self.detected_hsc = hdr.has_hsc;
            self.detected_savekey = hdr.has_savekey;
            self.detected_artifact = hdr.artifact_composite;
            self.mapper_7800 = hdr.mapper;
            self.a78_header = Some(hdr);
            self.rom = rom_slice.to_vec();
            return Ok(());
        }

        // Atari 2600 ROM (`.a26` / `.bin`)
        let mapper = detect_2600_mapper(bytes);
        self.load_2600_with_mapper(bytes, mapper)
    }

    /// Loads an Atari 2600 ROM with an explicit [`Mapper2600`] (useful for unit tests).
    pub fn load_2600_with_mapper(
        &mut self,
        bytes: &[u8],
        mapper: Mapper2600,
    ) -> Result<(), CoreError> {
        if bytes.is_empty() {
            return Err(CoreError::InvalidMedia(String::from(
                "empty Atari 2600 cartridge image",
            )));
        }
        self.reset_state(true);
        self.patched_rom = None;
        self.mounted = true;
        self.hardware = ActiveAtariHardware::Atari2600;
        self.detected_region = None;
        self.detected_controller = None;
        self.detected_pokey = AtariPokeyMode::Off;
        self.detected_hsc = false;
        self.detected_savekey = false;
        self.detected_artifact = false;
        self.a78_header = None;
        self.mapper_2600 = mapper;
        self.rom = bytes.to_vec();

        // Populate DPC+ initial display & frequency RAM from ROM tail if present
        if matches!(mapper, Mapper2600::DpcPlus) && bytes.len() >= 28 * 1024 {
            // Standard DPC+ layout: 3K ARM header (or 0) + 24K 6507 banks + 4K display + 1K freq
            let base = if bytes.len() >= 32 * 1024 {
                27 * 1024
            } else {
                24 * 1024
            };
            let disp_len = 4096.min(bytes.len().saturating_sub(base));
            self.exram[..disp_len].copy_from_slice(&bytes[base..base + disp_len]);
            let freq_base = base + 4096;
            if freq_base < bytes.len() {
                let flen = 1024.min(bytes.len() - freq_base);
                self.dpc_plus_freq_ram[..flen].copy_from_slice(&bytes[freq_base..freq_base + flen]);
            }
        }
        self.reset_state(false);
        Ok(())
    }

    pub fn eject(&mut self) {
        *self = Self::empty();
    }

    pub fn reset_state(&mut self, clear_ram: bool) {
        if clear_ram {
            self.ram_2600.fill(0);
            self.exram.fill(0);
            self.dpc_plus_freq_ram.fill(0);
            if matches!(self.mapper_2600, Mapper2600::DpcPlus) && self.rom.len() >= 28 * 1024 {
                let base = if self.rom.len() >= 32 * 1024 {
                    27 * 1024
                } else {
                    24 * 1024
                };
                let disp_len = 4096.min(self.rom.len().saturating_sub(base));
                self.exram[..disp_len].copy_from_slice(&self.rom[base..base + disp_len]);
                let freq_base = base + 4096;
                if freq_base < self.rom.len() {
                    let flen = 1024.min(self.rom.len() - freq_base);
                    self.dpc_plus_freq_ram[..flen]
                        .copy_from_slice(&self.rom[freq_base..freq_base + flen]);
                }
            }
        }
        self.bank = match self.mapper_2600 {
            Mapper2600::F8 { .. } | Mapper2600::Dpc => 0,
            // Real DPC+ starts in bank 5 ($1FFB)!
            Mapper2600::DpcPlus => 5,
            _ => 0,
        };
        self.e0_banks = [0, 1, 2];
        self.e7_ram_mode = false;
        self.e7_ram_bank = 0;
        self.fe_last_stack_access = false;
        self.ram_bank_7800 = 0;
        self.dpc.reset();
    }

    /// Rebuilds the CoW patched ROM view whenever `ROM:` cheats change.
    pub fn apply_rom_patches(&mut self, patches: &[RomCheatPatch]) {
        if patches.is_empty() || self.rom.is_empty() {
            self.patched_rom = None;
            return;
        }
        let mut copy = self.rom.clone();
        for p in patches {
            let idx = p.addr as usize;
            if idx < copy.len() {
                if let Some(cmp) = p.compare {
                    if copy[idx] != cmp {
                        continue;
                    }
                }
                copy[idx] = p.value;
            }
        }
        self.patched_rom = Some(copy);
    }

    #[inline]
    fn active_rom(&self) -> &[u8] {
        self.patched_rom.as_deref().unwrap_or(&self.rom)
    }

    #[inline]
    fn rom_byte(&self, idx: usize) -> u8 {
        let rom = self.active_rom();
        if rom.is_empty() {
            0xFF
        } else {
            rom[idx % rom.len()]
        }
    }

    /// Ticks DPC / DPC+ music fetchers once per 6507 CPU cycle.
    #[inline]
    pub fn tick_2600_cycle(&mut self) {
        match self.mapper_2600 {
            Mapper2600::Dpc => self.dpc.tick_cpu_cycle(false),
            Mapper2600::DpcPlus => self.dpc.tick_cpu_cycle(true),
            _ => {}
        }
    }

    /// Snoop hook called on EVERY 2600 bus cycle across `$0000..=$1FFF` (supports `3F`, `UA`, and
    /// Activision `FE` `$01FE` next-cycle bank switching on both `$0xxx` and `$1xxx` accesses).
    #[inline]
    pub fn snoop_2600_low(&mut self, addr: u16, val: u8, is_write: bool) {
        match self.mapper_2600 {
            Mapper2600::Bank3F => {
                if is_write && addr <= 0x003F {
                    let banks = (self.rom.len() / 2048).max(1);
                    self.bank = ((val as usize) % banks) as u8;
                }
            }
            Mapper2600::Ua => {
                if addr == 0x0220 {
                    self.bank = 0;
                } else if addr == 0x0240 {
                    self.bank = 1;
                }
            }
            Mapper2600::Fe => {
                if self.fe_last_stack_access {
                    // Bit 5 of data byte on the cycle immediately following $01FE selects bank
                    // (0 = $Dxxx -> bank 1, 1 = $Fxxx -> bank 0).
                    self.bank = if (val & 0x20) == 0 { 1 } else { 0 };
                }
                self.fe_last_stack_access = addr == 0x01FE;
            }
            _ => {}
        }
    }

    /// Reads cartridge address space on Atari 2600 (`$1000..=$1FFF`).
    pub fn read_2600(&mut self, addr: u16) -> u8 {
        let off = usize::from(addr & 0x0FFF);
        match self.mapper_2600 {
            Mapper2600::Rom2K => self.rom_byte(off & 0x07FF),
            Mapper2600::Rom4K => self.rom_byte(off),
            Mapper2600::F8 { superchip } => {
                if off == 0x0FF8 {
                    self.bank = 0;
                } else if off == 0x0FF9 {
                    self.bank = 1;
                }
                if superchip && (0x0080..=0x00FF).contains(&off) {
                    return self.ram_2600[off - 0x0080];
                }
                self.rom_byte(usize::from(self.bank & 1) * 4096 + off)
            }
            Mapper2600::F6 { superchip } => {
                if (0x0FF6..=0x0FF9).contains(&off) {
                    self.bank = (off - 0x0FF6) as u8;
                }
                if superchip && (0x0080..=0x00FF).contains(&off) {
                    return self.ram_2600[off - 0x0080];
                }
                self.rom_byte(usize::from(self.bank & 3) * 4096 + off)
            }
            Mapper2600::F4 { superchip } => {
                if (0x0FF4..=0x0FFB).contains(&off) {
                    self.bank = (off - 0x0FF4) as u8;
                }
                if superchip && (0x0080..=0x00FF).contains(&off) {
                    return self.ram_2600[off - 0x0080];
                }
                self.rom_byte(usize::from(self.bank & 7) * 4096 + off)
            }
            Mapper2600::Fe | Mapper2600::Ua => {
                self.rom_byte(usize::from(self.bank & 1) * 4096 + off)
            }
            Mapper2600::E0 => {
                if (0x0FE0..=0x0FE7).contains(&off) {
                    self.e0_banks[0] = (off - 0x0FE0) as u8;
                } else if (0x0FE8..=0x0FEF).contains(&off) {
                    self.e0_banks[1] = (off - 0x0FE8) as u8;
                } else if (0x0FF0..=0x0FF7).contains(&off) {
                    self.e0_banks[2] = (off - 0x0FF0) as u8;
                }
                let slice = off >> 10;
                let bank = if slice < 3 {
                    usize::from(self.e0_banks[slice] & 7)
                } else {
                    7
                };
                self.rom_byte(bank * 1024 + (off & 0x03FF))
            }
            Mapper2600::E7 => {
                if (0x0FE0..=0x0FE6).contains(&off) {
                    self.bank = (off - 0x0FE0) as u8;
                    self.e7_ram_mode = false;
                } else if off == 0x0FE7 {
                    self.e7_ram_mode = true;
                } else if (0x0FE8..=0x0FEB).contains(&off) {
                    self.e7_ram_bank = (off - 0x0FE8) as u8;
                }
                if off < 0x0800 {
                    if self.e7_ram_mode {
                        if off >= 0x0400 {
                            return self.ram_2600[off - 0x0400];
                        }
                        return 0xFF;
                    }
                    self.rom_byte(usize::from(self.bank) * 2048 + off)
                } else if (0x0900..0x0A00).contains(&off) {
                    self.ram_2600[1024 + usize::from(self.e7_ram_bank & 3) * 256 + (off & 0xFF)]
                } else {
                    // Fixed last 2 KiB bank at `$1800..=$1FFF` (minus RAM window `$1800..$19FF`)
                    let last_base = self.rom.len().saturating_sub(2048);
                    self.rom_byte(last_base + (off & 0x07FF))
                }
            }
            Mapper2600::Bank3F => {
                if off < 0x0800 {
                    self.rom_byte(usize::from(self.bank) * 2048 + off)
                } else {
                    let last_base = self.rom.len().saturating_sub(2048);
                    self.rom_byte(last_base + (off - 0x0800))
                }
            }
            Mapper2600::Fa => {
                if (0x0FF8..=0x0FFA).contains(&off) {
                    self.bank = (off - 0x0FF8) as u8;
                }
                if (0x0100..=0x01FF).contains(&off) {
                    return self.ram_2600[off - 0x0100];
                }
                self.rom_byte(usize::from(self.bank.min(2)) * 4096 + off)
            }
            Mapper2600::Dpc => self.read_dpc(off),
            Mapper2600::DpcPlus => self.read_dpc_plus(off),
        }
    }

    /// Writes cartridge address space on Atari 2600 (`$1000..=$1FFF`).
    /// Returns `true` if on-cart RAM was modified (for Dirty-Page Rewind).
    pub fn write_2600(&mut self, addr: u16, val: u8) -> bool {
        let off = usize::from(addr & 0x0FFF);
        match self.mapper_2600 {
            Mapper2600::F8 { superchip } => {
                if off == 0x0FF8 {
                    self.bank = 0;
                } else if off == 0x0FF9 {
                    self.bank = 1;
                }
                if superchip && off < 0x0080 {
                    self.ram_2600[off] = val;
                    return true;
                }
                false
            }
            Mapper2600::F6 { superchip } => {
                if (0x0FF6..=0x0FF9).contains(&off) {
                    self.bank = (off - 0x0FF6) as u8;
                }
                if superchip && off < 0x0080 {
                    self.ram_2600[off] = val;
                    return true;
                }
                false
            }
            Mapper2600::F4 { superchip } => {
                if (0x0FF4..=0x0FFB).contains(&off) {
                    self.bank = (off - 0x0FF4) as u8;
                }
                if superchip && off < 0x0080 {
                    self.ram_2600[off] = val;
                    return true;
                }
                false
            }
            Mapper2600::E0 => {
                if (0x0FE0..=0x0FE7).contains(&off) {
                    self.e0_banks[0] = (off - 0x0FE0) as u8;
                } else if (0x0FE8..=0x0FEF).contains(&off) {
                    self.e0_banks[1] = (off - 0x0FE8) as u8;
                } else if (0x0FF0..=0x0FF7).contains(&off) {
                    self.e0_banks[2] = (off - 0x0FF0) as u8;
                }
                false
            }
            Mapper2600::E7 => {
                if (0x0FE0..=0x0FE6).contains(&off) {
                    self.bank = (off - 0x0FE0) as u8;
                    self.e7_ram_mode = false;
                } else if off == 0x0FE7 {
                    self.e7_ram_mode = true;
                } else if (0x0FE8..=0x0FEB).contains(&off) {
                    self.e7_ram_bank = (off - 0x0FE8) as u8;
                } else if self.e7_ram_mode && off < 0x0400 {
                    self.ram_2600[off] = val;
                    return true;
                } else if (0x0800..0x0900).contains(&off) {
                    self.ram_2600[1024 + usize::from(self.e7_ram_bank & 3) * 256 + (off & 0xFF)] =
                        val;
                    return true;
                }
                false
            }
            Mapper2600::Fa => {
                if (0x0FF8..=0x0FFA).contains(&off) {
                    self.bank = (off - 0x0FF8) as u8;
                } else if off < 0x0100 {
                    self.ram_2600[off] = val;
                    return true;
                }
                false
            }
            Mapper2600::Dpc => {
                self.write_dpc(off, val);
                false
            }
            Mapper2600::DpcPlus => self.write_dpc_plus(off, val),
            _ => false,
        }
    }

    /// Side-effect-free peek of Atari 2600 cartridge address `$1000..=$1FFF`.
    pub fn peek_2600(&self, addr: u16) -> u8 {
        let off = usize::from(addr & 0x0FFF);
        match self.mapper_2600 {
            Mapper2600::Rom2K => self.rom_byte(off & 0x07FF),
            Mapper2600::Rom4K => self.rom_byte(off),
            Mapper2600::F8 { superchip } => {
                if superchip && (0x0080..=0x00FF).contains(&off) {
                    self.ram_2600[off - 0x0080]
                } else {
                    self.rom_byte(usize::from(self.bank & 1) * 4096 + off)
                }
            }
            Mapper2600::F6 { superchip } => {
                if superchip && (0x0080..=0x00FF).contains(&off) {
                    self.ram_2600[off - 0x0080]
                } else {
                    self.rom_byte(usize::from(self.bank & 3) * 4096 + off)
                }
            }
            Mapper2600::F4 { superchip } => {
                if superchip && (0x0080..=0x00FF).contains(&off) {
                    self.ram_2600[off - 0x0080]
                } else {
                    self.rom_byte(usize::from(self.bank & 7) * 4096 + off)
                }
            }
            Mapper2600::Fe | Mapper2600::Ua => {
                self.rom_byte(usize::from(self.bank & 1) * 4096 + off)
            }
            Mapper2600::E0 => {
                let slice = off >> 10;
                let bank = if slice < 3 {
                    usize::from(self.e0_banks[slice] & 7)
                } else {
                    7
                };
                self.rom_byte(bank * 1024 + (off & 0x03FF))
            }
            Mapper2600::E7 => {
                if off < 0x0800 {
                    if self.e7_ram_mode && off >= 0x0400 {
                        self.ram_2600[off - 0x0400]
                    } else {
                        self.rom_byte(usize::from(self.bank) * 2048 + off)
                    }
                } else if (0x0900..0x0A00).contains(&off) {
                    self.ram_2600[1024 + usize::from(self.e7_ram_bank & 3) * 256 + (off & 0xFF)]
                } else {
                    let last_base = self.rom.len().saturating_sub(2048);
                    self.rom_byte(last_base + (off & 0x07FF))
                }
            }
            Mapper2600::Bank3F => {
                if off < 0x0800 {
                    self.rom_byte(usize::from(self.bank) * 2048 + off)
                } else {
                    let last_base = self.rom.len().saturating_sub(2048);
                    self.rom_byte(last_base + (off - 0x0800))
                }
            }
            Mapper2600::Fa => {
                if (0x0100..=0x01FF).contains(&off) {
                    self.ram_2600[off - 0x0100]
                } else {
                    self.rom_byte(usize::from(self.bank.min(2)) * 4096 + off)
                }
            }
            Mapper2600::Dpc => self.rom_byte(usize::from(self.bank & 1) * 4096 + off),
            Mapper2600::DpcPlus => {
                let bank_base = if self.rom.len() >= 32 * 1024 { 3072 } else { 0 };
                self.rom_byte(bank_base + usize::from(self.bank % 6) * 4096 + off)
            }
        }
    }

    fn read_dpc(&mut self, off: usize) -> u8 {
        if off == 0x0FF8 {
            self.bank = 0;
        } else if off == 0x0FF9 {
            self.bank = 1;
        }
        if off >= 0x0040 {
            return self.rom_byte(usize::from(self.bank & 1) * 4096 + off);
        }
        let reg = off & 0x3F;
        let df = reg & 0x07;
        let func = reg >> 3;
        match func {
            0 => {
                if df < 4 {
                    self.dpc.next_rng8()
                } else {
                    self.dpc.dpc_music_amplitude()
                }
            }
            1..=7 => {
                let low = (self.dpc.counters[df] & 0xFF) as u8;
                // 1) Top comparator sets flag BEFORE reading/masking so tops == bots works!
                if low == self.dpc.tops[df] {
                    self.dpc.flags[df] = 0xFF;
                }
                let flag = self.dpc.flags[df];
                let idx = 8192 + (2047 - usize::from(self.dpc.counters[df] & 0x07FF));
                let byte = self.rom_byte(idx);
                let result = match func {
                    1 => byte,            // $1008..$100F: DFxDATA
                    2 | 3 => byte & flag, // $1010..$101F: DFxDATAW (windowed)
                    4..=6 => byte,        // $1020..$1037: DFxDATA
                    _ => flag,            // $1038..$103F: DFxFLAG (func == 7)
                };
                // 2) Bottom comparator clears flag AFTER reading so bottom row is included!
                if low == self.dpc.bots[df] {
                    self.dpc.flags[df] = 0x00;
                }
                // 3) Decrement counter for all non-music data fetchers (including DFxFLAG!)
                if df < 5 || !self.dpc.music_mode[df - 5] {
                    self.dpc.counters[df] = self.dpc.counters[df].wrapping_sub(1) & 0x07FF;
                }
                result
            }
            _ => 0x00,
        }
    }

    fn write_dpc(&mut self, off: usize, val: u8) {
        if off == 0x0FF8 {
            self.bank = 0;
            return;
        } else if off == 0x0FF9 {
            self.bank = 1;
            return;
        }
        if !(0x0040..0x0080).contains(&off) {
            return;
        }
        let reg = (off - 0x0040) & 0x3F;
        let df = reg & 0x07;
        match reg >> 3 {
            0 => self.dpc.tops[df] = val,
            1 => self.dpc.bots[df] = val,
            2 => self.dpc.counters[df] = (self.dpc.counters[df] & 0x0700) | u16::from(val),
            3 => {
                self.dpc.counters[df] =
                    (self.dpc.counters[df] & 0x00FF) | (u16::from(val & 0x07) << 8);
                // Real DPC clears flags[df] when DFxHI is written
                self.dpc.flags[df] = 0x00;
                if df >= 5 {
                    self.dpc.music_mode[df - 5] = (val & 0x10) != 0;
                }
            }
            6 => self.dpc.rng8 = 0x01,
            _ => {}
        }
    }

    #[inline]
    fn read_dpc_plus_reg(&mut self, off: usize) -> u8 {
        let func = off >> 3;
        let df = off & 0x07;
        match func {
            // Official DPCplus.h read registers $1000..=$1007:
            // $1000=RANDOM0NEXT, $1001=RANDOM0PRIOR, $1002..$1004=RANDOM1..3, $1005=AMPLITUDE
            0 => match df {
                0 => (self.dpc.next_rng32() & 0xFF) as u8,
                1 => (self.dpc.prior_rng32() & 0xFF) as u8,
                2 => ((self.dpc.rng32 >> 8) & 0xFF) as u8,
                3 => ((self.dpc.rng32 >> 16) & 0xFF) as u8,
                4 => ((self.dpc.rng32 >> 24) & 0xFF) as u8,
                5 => self.dpc.dpc_plus_music_amplitude(&self.exram[..4096]),
                _ => 0,
            },
            // Standard data fetchers DF0DATA..DF7DATA ($1008..=$100F, auto-increment)
            1 => {
                let addr = usize::from(self.dpc.counters[df] & 0x0FFF);
                let byte = self.exram[addr];
                self.dpc.counters[df] = self.dpc.counters[df].wrapping_add(1) & 0x0FFF;
                byte
            }
            // Windowed data fetchers DF0DATAW..DF7DATAW ($1010..=$1017, handles top > bot wrap!)
            2 => {
                let low = (self.dpc.counters[df] & 0xFF) as u8;
                let top = self.dpc.tops[df];
                let bot = self.dpc.bots[df];
                let in_win = low.wrapping_sub(top) <= bot.wrapping_sub(top);
                let addr = usize::from(self.dpc.counters[df] & 0x0FFF);
                let byte = if in_win { self.exram[addr] } else { 0 };
                self.dpc.counters[df] = self.dpc.counters[df].wrapping_add(1) & 0x0FFF;
                byte
            }
            // Fractional data fetchers DF0FRACDATA..DF7FRACDATA ($1018..=$101F, 12.8 fixed point)
            3 => {
                let addr = ((self.dpc.frac_counters[df] >> 8) & 0x0FFF) as usize;
                let byte = self.exram[addr];
                self.dpc.frac_counters[df] = self.dpc.frac_counters[df]
                    .wrapping_add(u32::from(self.dpc.frac_increments[df]))
                    & 0x000F_FFFF;
                byte
            }
            // Window flags DF0FLAG..DF7FLAG ($1020..=$1027, handles top > bot wrap!)
            _ => {
                let low = (self.dpc.counters[df] & 0xFF) as u8;
                let top = self.dpc.tops[df];
                let bot = self.dpc.bots[df];
                if low.wrapping_sub(top) <= bot.wrapping_sub(top) {
                    0xFF
                } else {
                    0x00
                }
            }
        }
    }

    fn read_dpc_plus(&mut self, off: usize) -> u8 {
        if (0x0FF6..=0x0FFB).contains(&off) {
            self.bank = (off - 0x0FF6) as u8;
        }
        if off < 0x0028 {
            self.dpc.fast_fetch_armed = false;
            return self.read_dpc_plus_reg(off);
        }

        let bank_base = if self.rom.len() >= 32 * 1024 { 3072 } else { 0 };
        let byte = self.rom_byte(bank_base + usize::from(self.bank % 6) * 4096 + off);

        // DPC+ FastFetch: intercepts `LDA #$xx` (`$A9` followed by immediate `< $28`) to read
        // DPC+ register `$1000 + imm` in 2 cycles!
        if self.dpc.fast_fetch {
            if self.dpc.fast_fetch_armed {
                self.dpc.fast_fetch_armed = false;
                if byte < 0x28 {
                    return self.read_dpc_plus_reg(usize::from(byte));
                }
            } else if byte == 0xA9 {
                self.dpc.fast_fetch_armed = true;
            }
        }
        byte
    }

    fn write_dpc_plus(&mut self, off: usize, val: u8) -> bool {
        if (0x0FF6..=0x0FFB).contains(&off) {
            self.bank = (off - 0x0FF6) as u8;
            return false;
        }
        if !(0x0028..0x0080).contains(&off) {
            return false;
        }
        let reg = off - 0x0028;
        let df = reg & 0x07;
        match reg >> 3 {
            // $1028..=$103F: DF0..DF7 fractional low/high/inc
            0 => {
                self.dpc.frac_counters[df] =
                    (self.dpc.frac_counters[df] & 0x000F_0000) | (u32::from(val) << 8);
            }
            1 => {
                self.dpc.frac_counters[df] =
                    (self.dpc.frac_counters[df] & 0x0000_FFFF) | (u32::from(val & 0x0F) << 16);
            }
            2 => {
                self.dpc.frac_increments[df] = val;
            }
            // $1040..=$105F: DF0..DF7 standard top/bot/low/high
            3 => self.dpc.tops[df] = val,
            4 => self.dpc.bots[df] = val,
            5 => {
                self.dpc.counters[df] = (self.dpc.counters[df] & 0x0F00) | u16::from(val);
            }
            6 => {
                self.dpc.counters[df] =
                    (self.dpc.counters[df] & 0x00FF) | (u16::from(val & 0x0F) << 8);
            }
            // $1060..=$1067: DF0PUSH..DF7PUSH (pre-decrement & write Display RAM)
            7 => {
                self.dpc.counters[df] = self.dpc.counters[df].wrapping_sub(1) & 0x0FFF;
                let addr = usize::from(self.dpc.counters[df]);
                self.exram[addr] = val;
                return true;
            }
            // $1068..=$106F: DF0WRITE..DF7WRITE (write Display RAM & post-increment)
            8 => {
                let addr = usize::from(self.dpc.counters[df] & 0x0FFF);
                self.exram[addr] = val;
                self.dpc.counters[df] = self.dpc.counters[df].wrapping_add(1) & 0x0FFF;
                return true;
            }
            // $1070..=$107F: FASTFETCH ($1070), PARAMETER ($1071), CALLFUNCTION ($1072),
            // WAVEFORM0..2 ($1075..=$1077), NOTE0..2 ($1078..=$107A)
            9 => match off {
                0x0070 => {
                    self.dpc.fast_fetch = val == 0x00;
                    if !self.dpc.fast_fetch {
                        self.dpc.fast_fetch_armed = false;
                    }
                }
                0x0071 | 0x0072 => {}
                0x0075..=0x0077 => {
                    self.dpc.music_wave[off - 0x0075] = u16::from(val & 0x7F) << 5;
                }
                _ => {}
            },
            10 if (0x0078..=0x007A).contains(&off) => {
                let voice = off - 0x0078;
                let note_idx = usize::from(val) * 4;
                if note_idx + 4 <= self.dpc_plus_freq_ram.len() {
                    self.dpc.music_freq[voice] = u32::from_le_bytes([
                        self.dpc_plus_freq_ram[note_idx],
                        self.dpc_plus_freq_ram[note_idx + 1],
                        self.dpc_plus_freq_ram[note_idx + 2],
                        self.dpc_plus_freq_ram[note_idx + 3],
                    ]);
                } else {
                    self.dpc.music_freq[voice] = u32::from(val) << 18;
                }
            }
            _ => {}
        }
        false
    }

    /// Returns `true` when this 7800 cartridge maps ROM or RAM inside `$4000..=$7FFF`
    /// (used to decide whether `$4000` POKEY mirrors across all of `$4000..=$7FFF`).
    #[inline]
    pub fn has_4000_window(&self) -> bool {
        match self.mapper_7800 {
            Mapper7800::Flat => self.rom.len() > 32 * 1024,
            Mapper7800::Linear {
                ram_4000,
                mirror_ram,
                banked_ram_4000,
                bankset,
            } => {
                let side_len = if bankset && self.rom.len() >= 32 * 1024 {
                    self.rom.len() / 2
                } else {
                    self.rom.len()
                };
                ram_4000 || mirror_ram || banked_ram_4000 || side_len > 32 * 1024
            }
            Mapper7800::SuperGame {
                ram_4000,
                mirror_ram,
                rom_4000,
                bank6_4000,
                banked_ram_4000,
                ..
            } => ram_4000 || mirror_ram || rom_4000 || bank6_4000 || banked_ram_4000,
            Mapper7800::Absolute | Mapper7800::Activision => true,
        }
    }

    /// Reads Atari 7800 cartridge ROM / EXRAM (`$4000..=$FFFF`).
    #[inline]
    pub fn read_7800(&self, addr: u16, is_maria_dma: bool) -> u8 {
        let rom = self.active_rom();
        if rom.is_empty() {
            return 0xFF;
        }
        match self.mapper_7800 {
            Mapper7800::Flat => {
                let len = rom.len();
                let base = 0x1_0000usize.saturating_sub(len);
                let a = usize::from(addr);
                if a >= base {
                    rom[a - base]
                } else {
                    0xFF
                }
            }
            Mapper7800::Linear {
                ram_4000,
                mirror_ram,
                banked_ram_4000,
                bankset,
            } => {
                if (0x4000..=0x7FFF).contains(&addr) {
                    let off = usize::from(addr - 0x4000);
                    if banked_ram_4000 {
                        let bank_off = usize::from(self.ram_bank_7800 & 1) << 14;
                        return self.exram[bank_off + off];
                    } else if mirror_ram {
                        return self.exram[off & 0x1FFF];
                    } else if ram_4000 {
                        return self.exram[off];
                    }
                }
                let (half_base, half_len) = if bankset && rom.len() >= 32 * 1024 {
                    let half = rom.len() / 2;
                    if is_maria_dma {
                        (half, half)
                    } else {
                        (0, half)
                    }
                } else {
                    (0, rom.len())
                };
                let base = 0x1_0000usize.saturating_sub(half_len);
                let a = usize::from(addr);
                if a >= base {
                    rom[half_base + (a - base)]
                } else {
                    0xFF
                }
            }
            Mapper7800::SuperGame {
                ram_4000,
                mirror_ram,
                rom_4000,
                bank6_4000,
                banked_ram_4000,
                bankset,
            } => {
                let bank_size = 16 * 1024;
                // Bankset splits ROM in half: lower half for CPU, upper half for MARIA DMA!
                let (half_base, half_len) = if bankset && rom.len() >= 32 * 1024 {
                    let half = rom.len() / 2;
                    if is_maria_dma {
                        (half, half)
                    } else {
                        (0, half)
                    }
                } else {
                    (0, rom.len())
                };
                let num_banks = (half_len / bank_size).max(1);
                // 144 KiB SuperGame (`rom_4000` with 9 × 16 KiB banks): file bank 0 maps to
                // `$4000..=$7FFF`, while switchable banks `0..7` start at `+16 KiB` (file banks 1..8).
                let is_144k_exrom = rom_4000 && num_banks == 9;
                match addr {
                    0x4000..=0x7FFF => {
                        let off = usize::from(addr - 0x4000);
                        if banked_ram_4000 {
                            let bank_off = usize::from(self.ram_bank_7800 & 1) << 14;
                            self.exram[bank_off + off]
                        } else if mirror_ram {
                            self.exram[off & 0x1FFF]
                        } else if ram_4000 {
                            self.exram[off]
                        } else if is_144k_exrom {
                            rom[half_base + off]
                        } else if bank6_4000 || rom_4000 {
                            let b = 6 % num_banks;
                            rom[half_base + b * bank_size + off]
                        } else {
                            0xFF
                        }
                    }
                    0x8000..=0xBFFF => {
                        let off = usize::from(addr - 0x8000);
                        let b = if is_144k_exrom {
                            1 + (usize::from(self.bank) % (num_banks - 1))
                        } else {
                            usize::from(self.bank) % num_banks
                        };
                        rom[half_base + b * bank_size + off]
                    }
                    0xC000..=0xFFFF => {
                        let off = usize::from(addr - 0xC000);
                        let last = num_banks - 1;
                        rom[half_base + last * bank_size + off]
                    }
                    _ => 0xFF,
                }
            }
            Mapper7800::Absolute => {
                let num_banks = (rom.len() / 16384).max(1);
                match addr {
                    0x4000..=0x7FFF => {
                        let b = usize::from(self.bank & 0x01) % num_banks;
                        rom[b * 16384 + usize::from(addr - 0x4000)]
                    }
                    0x8000..=0xFFFF => {
                        let fixed_base = rom.len().saturating_sub(32768);
                        rom[(fixed_base + usize::from(addr - 0x8000)) % rom.len()]
                    }
                    _ => 0xFF,
                }
            }
            Mapper7800::Activision => {
                let num_banks = (rom.len() / 16384).max(1);
                let b6 = 6 % num_banks;
                let b7 = 7 % num_banks;
                match addr {
                    // Fixed 8 KiB halves of Banks 6 & 7 per real Atari 7800 Activision board:
                    // $4000..$5FFF = Bank 6 + $2000, $6000..$7FFF = Bank 6 + $0000,
                    // $8000..$9FFF = Bank 7 + $2000, $E000..$FFFF = Bank 7 + $0000 (vectors!)
                    0x4000..=0x5FFF => rom[(b6 * 16384 + 0x2000 + usize::from(addr - 0x4000)) % rom.len()],
                    0x6000..=0x7FFF => rom[(b6 * 16384 + usize::from(addr - 0x6000)) % rom.len()],
                    0x8000..=0x9FFF => rom[(b7 * 16384 + 0x2000 + usize::from(addr - 0x8000)) % rom.len()],
                    0xA000..=0xDFFF => {
                        let b = usize::from(self.bank & 0x07) % num_banks;
                        rom[(b * 16384 + usize::from(addr - 0xA000)) % rom.len()]
                    }
                    0xE000..=0xFFFF => rom[(b7 * 16384 + usize::from(addr - 0xE000)) % rom.len()],
                    _ => 0xFF,
                }
            }
        }
    }

    /// Writes Atari 7800 cartridge space (`$4000..=$FFFF`). Returns `Some(exram_offset)` when
    /// SuperGame / Linear EXRAM was modified (for Dirty-Page Rewind tracking).
    #[inline]
    pub fn write_7800(&mut self, addr: u16, val: u8) -> Option<usize> {
        match self.mapper_7800 {
            Mapper7800::Linear {
                ram_4000,
                mirror_ram,
                banked_ram_4000,
                ..
            } => match addr {
                0x4000..=0x7FFF if banked_ram_4000 => {
                    let off = (usize::from(self.ram_bank_7800 & 1) << 14) + usize::from(addr - 0x4000);
                    self.exram[off] = val;
                    Some(off)
                }
                0x4000..=0x7FFF if mirror_ram => {
                    let off = usize::from(addr - 0x4000) & 0x1FFF;
                    self.exram[off] = val;
                    Some(off)
                }
                0x4000..=0x7FFF if ram_4000 => {
                    let off = usize::from(addr - 0x4000);
                    self.exram[off] = val;
                    Some(off)
                }
                0x8000..=0xBFFF if banked_ram_4000 => {
                    self.ram_bank_7800 = (val >> 5) & 0x01;
                    None
                }
                _ => None,
            },
            Mapper7800::SuperGame {
                ram_4000,
                mirror_ram,
                banked_ram_4000,
                ..
            } => match addr {
                0x4000..=0x7FFF if banked_ram_4000 => {
                    let off = (usize::from(self.ram_bank_7800 & 1) << 14) + usize::from(addr - 0x4000);
                    self.exram[off] = val;
                    Some(off)
                }
                0x4000..=0x7FFF if mirror_ram => {
                    let off = usize::from(addr - 0x4000) & 0x1FFF;
                    self.exram[off] = val;
                    Some(off)
                }
                0x4000..=0x7FFF if ram_4000 => {
                    let off = usize::from(addr - 0x4000);
                    self.exram[off] = val;
                    Some(off)
                }
                0x8000..=0xBFFF => {
                    self.bank = val & 0x1F;
                    if banked_ram_4000 {
                        self.ram_bank_7800 = (val >> 5) & 0x01;
                    }
                    None
                }
                _ => None,
            },
            Mapper7800::Absolute => {
                if (0x8000..=0xBFFF).contains(&addr) {
                    self.bank = val.saturating_sub(1) & 0x01;
                }
                None
            }
            Mapper7800::Activision => {
                if (0xFF80..=0xFF87).contains(&addr) {
                    self.bank = (addr - 0xFF80) as u8;
                }
                None
            }
            Mapper7800::Flat => None,
        }
    }

    pub fn save_state(&self) -> CartridgeState {
        CartridgeState {
            hardware: self.hardware,
            mapper_2600: self.mapper_2600,
            mapper_7800: self.mapper_7800,
            bank: self.bank,
            e0_banks: self.e0_banks,
            e7_ram_mode: self.e7_ram_mode,
            e7_ram_bank: self.e7_ram_bank,
            fe_last_stack_access: self.fe_last_stack_access,
            ram_bank_7800: self.ram_bank_7800,
            dpc: self.dpc.clone(),
            dpc_plus_freq_ram: self.dpc_plus_freq_ram.to_vec(),
        }
    }

    pub fn load_state(&mut self, s: &CartridgeState) {
        self.hardware = s.hardware;
        self.mapper_2600 = s.mapper_2600;
        self.mapper_7800 = s.mapper_7800;
        self.bank = s.bank;
        self.e0_banks = s.e0_banks;
        self.e7_ram_mode = s.e7_ram_mode;
        self.e7_ram_bank = s.e7_ram_bank;
        self.fe_last_stack_access = s.fe_last_stack_access;
        self.ram_bank_7800 = s.ram_bank_7800;
        self.dpc = s.dpc.clone();
        if s.dpc_plus_freq_ram.len() == self.dpc_plus_freq_ram.len() {
            self.dpc_plus_freq_ram.copy_from_slice(&s.dpc_plus_freq_ram);
        }
    }
}

/// Searches `rom` for a specific byte sequence.
fn contains_seq(rom: &[u8], needle: &[u8]) -> bool {
    rom.windows(needle.len()).any(|w| w == needle)
}

/// Checks whether `rom` contains an absolute 6507 instruction (`LDA`/`STA`/`LDX`/`LDY`/`BIT`/
/// `CMP`/`STX`/`STY`) targeting any mirrored cartridge hotspot `(hi & 0x1F) == 0x1F` with low byte
/// in `lo_min..=lo_max` (covers `$1Fxx`, `$3Fxx`, `$5Fxx`, `$7Fxx`, `$9Fxx`, `$BFxx`, `$DFxx`, `$FFxx`).
fn has_cart_hotspot(rom: &[u8], lo_min: u8, lo_max: u8) -> bool {
    rom.windows(3).any(|w| {
        matches!(
            w[0],
            0xAD | 0x8D | 0xAE | 0xAC | 0x2C | 0xCD | 0x8E | 0x8C
        ) && (lo_min..=lo_max).contains(&w[1])
            && (w[2] & 0x1F) == 0x1F
    })
}

/// Checks whether EVERY 4 KiB bank's first 256 bytes are uniform (`0x00` or `0xFF`), the standard
/// Atari 2600 Superchip (128B RAM at `$1000..=$10FF`) signature across all banks.
fn has_superchip_signature(rom: &[u8]) -> bool {
    if rom.len() < 4096 || !rom.len().is_multiple_of(4096) {
        return false;
    }
    rom.chunks_exact(4096).all(|bank| {
        let first = bank[0];
        (first == 0x00 || first == 0xFF) && bank[..256].iter().all(|&b| b == first)
    })
}

/// Clean-room heuristic Atari 2600 bankswitching mapper auto-detector.
pub fn detect_2600_mapper(rom: &[u8]) -> Mapper2600 {
    let len = rom.len();
    if len <= 2048 {
        return Mapper2600::Rom2K;
    }
    if len <= 4096 {
        return Mapper2600::Rom4K;
    }
    // DPC+ signature (`"DPC+"` in header or 29..32 KiB with `"DPC+"`)
    if (28 * 1024..=33 * 1024).contains(&len) && contains_seq(rom, b"DPC+") {
        return Mapper2600::DpcPlus;
    }
    // Classic DPC (10 KiB = 8 KiB ROM + 2 KiB graphics data, ~10240..10496 bytes)
    if (10_240..=10_496).contains(&len) {
        return Mapper2600::Dpc;
    }
    // CBS RAM Plus (FA): 12 KiB
    if len == 12_288 {
        return Mapper2600::Fa;
    }
    // 8 KiB mappers: UA, E0, FE, 3F, or F8 (+ optional Superchip)
    if len == 8_192 {
        // UA hotspots: STA/LDA $0220 or $0240 (`8D 20 02`, `AD 20 02`, `8D 40 02`, `AD 40 02`)
        if contains_seq(rom, &[0x8D, 0x20, 0x02])
            || contains_seq(rom, &[0xAD, 0x20, 0x02])
            || contains_seq(rom, &[0x8D, 0x40, 0x02])
            || contains_seq(rom, &[0xAD, 0x40, 0x02])
        {
            return Mapper2600::Ua;
        }
        let has_f8_hotspot = has_cart_hotspot(rom, 0xF8, 0xF9);
        // E0 hotspots: mirrored accesses to `$xFE0..=$xFF7` across LDA/STA/LDX/LDY/BIT/CMP
        if has_cart_hotspot(rom, 0xE0, 0xF7) && !has_f8_hotspot {
            return Mapper2600::E0;
        }
        // 3F Tigervision: STA $3F (`85 3F`) occurring at least twice
        let count_3f = rom.windows(2).filter(|w| *w == [0x85, 0x3F]).count();
        if count_3f >= 2 && !has_f8_hotspot {
            return Mapper2600::Bank3F;
        }
        // FE Activision: JSR to `$Dxxx`/`$Fxxx` paired with bit 5 bank selection (`20 xx D0..DF` + `20 xx F0..FF`)
        let has_fe_d = rom.windows(3).any(|w| w[0] == 0x20 && (w[2] & 0xF0) == 0xD0);
        let has_fe_f = rom.windows(3).any(|w| w[0] == 0x20 && (w[2] & 0xF0) == 0xF0);
        if has_fe_d && has_fe_f && !has_f8_hotspot {
            return Mapper2600::Fe;
        }
        return Mapper2600::F8 {
            superchip: has_superchip_signature(rom),
        };
    }
    // 16 KiB mappers: E7 or F6 (+ optional Superchip)
    if len == 16_384 {
        let has_f6_hotspot = has_cart_hotspot(rom, 0xF6, 0xF9);
        if has_cart_hotspot(rom, 0xE7, 0xEB) && !has_f6_hotspot {
            return Mapper2600::E7;
        }
        let count_3f = rom.windows(2).filter(|w| *w == [0x85, 0x3F]).count();
        if count_3f >= 2 && !has_f6_hotspot {
            return Mapper2600::Bank3F;
        }
        return Mapper2600::F6 {
            superchip: has_superchip_signature(rom),
        };
    }
    // 32 KiB: F4 (+ optional Superchip)
    if len == 32_768 {
        return Mapper2600::F4 {
            superchip: has_superchip_signature(rom),
        };
    }
    // Larger 2600 ROMs default to 3F Tigervision (supports up to 512 KiB)
    Mapper2600::Bank3F
}
