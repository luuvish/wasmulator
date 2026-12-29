// SPDX-License-Identifier: MIT
//! Clean-room SNES cartridge enhancement chip crate (`wasmulator-snes-coproc`).
//!
//! Implements 8 of the 9 v1 SNES coprocessors (SA-1 reuses `wasmulator-cpu-65816` in `sys-snes`):
//! - [`upd77c25::Upd77c25`]: Clean-room NEC uPD77C25 16-bit DSP LLE interpreter (BYO 8 KiB firmware)
//! - [`dsp1::Dsp1`]: Clean-room DSP-1 / DSP-1B math coprocessor HLE + BYO LLE slot
//! - [`dsp2::Dsp2`]: Clean-room DSP-2 bitmap coprocessor HLE + BYO LLE slot
//! - [`dsp3::Dsp3`]: Clean-room DSP-3 strategy/game-logic coprocessor HLE + BYO LLE slot
//! - [`dsp4::Dsp4`]: Clean-room DSP-4 track/horizon/OAM projection coprocessor HLE + BYO LLE slot
//! - [`superfx::SuperFx`]: Clean-room SuperFX / GSU-1 & GSU-2 16-bit RISC coprocessor
//! - [`cx4::Cx4`]: Clean-room Hitachi HG51B169 Cx4 vector/3D/wireframe/OAM coprocessor + runner
//! - [`sdd1::Sdd1`]: Clean-room algorithmic S-DD1 decompression ASIC + 4-bank MMC mapper
//! - [`obc1::Obc1`]: Clean-room OBC1 sprite OAM helper ASIC
//!
//! Strictly `#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`, zero `dyn` dispatch in hot loops,
//! zero proprietary ROM dumps or extracted lookup tables, and full deterministic `serde`
//! SaveState serialization.

#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;

pub mod cx4;
pub mod dsp1;
pub mod dsp2;
pub mod dsp3;
pub mod dsp4;
pub mod math;
pub mod obc1;
pub mod sdd1;
mod serde_arrays;
pub mod superfx;
pub mod upd77c25;

use alloc::boxed::Box;
use alloc::vec::Vec;
use serde::{Deserialize, Serialize};
use wasmulator_core_api::RegisterEntry;

pub use cx4::{Cx4, CX4_CACHE_WORDS, CX4_RAM_SIZE};
pub use dsp1::{Dsp1, Dsp1Variant};
pub use dsp2::Dsp2;
pub use dsp3::Dsp3;
pub use dsp4::{Dsp4, Dsp4OamEntry};
pub use obc1::{Obc1, OBC1_SRAM_SIZE};
pub use sdd1::{Sdd1, Sdd1BitplaneMode};
pub use superfx::{
    SuperFx, SuperFxVariant, CACHE_SIZE as SUPERFX_CACHE_SIZE, DEFAULT_GAME_PAK_RAM_SIZE,
    MAX_GAME_PAK_RAM_SIZE,
};
pub use upd77c25::{
    FirmwareError, Upd77c25, UpdFlags, DATA_RAM_WORDS, DATA_ROM_WORDS, PROGRAM_ROM_WORDS,
    UPD77C25_FIRMWARE_BYTES,
};

/// Identifies which enhancement chip variant is instantiated in [`SnesCoprocessor`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CoprocessorId {
    Dsp1,
    Dsp1B,
    Dsp2,
    Dsp3,
    Dsp4,
    SuperFx1,
    SuperFx2,
    Cx4,
    Sdd1,
    Obc1,
}

/// Unified static-dispatch SNES enhancement chip container (zero `dyn` overhead,
/// directly serializable into the `COPROCESSOR` SaveState section).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum SnesCoprocessor {
    Dsp1(Box<Dsp1>),
    Dsp2(Box<Dsp2>),
    Dsp3(Box<Dsp3>),
    Dsp4(Box<Dsp4>),
    SuperFx(Box<SuperFx>),
    Cx4(Box<Cx4>),
    Sdd1(Box<Sdd1>),
    Obc1(Box<Obc1>),
}

impl SnesCoprocessor {
    /// Constructs a new coprocessor matching `id`.
    pub fn from_id(id: CoprocessorId) -> Self {
        match id {
            CoprocessorId::Dsp1 => Self::Dsp1(Box::new(Dsp1::new(Dsp1Variant::Dsp1))),
            CoprocessorId::Dsp1B => Self::Dsp1(Box::new(Dsp1::new(Dsp1Variant::Dsp1B))),
            CoprocessorId::Dsp2 => Self::Dsp2(Box::default()),
            CoprocessorId::Dsp3 => Self::Dsp3(Box::default()),
            CoprocessorId::Dsp4 => Self::Dsp4(Box::default()),
            CoprocessorId::SuperFx1 => Self::SuperFx(Box::new(SuperFx::new(
                SuperFxVariant::Gsu1,
                DEFAULT_GAME_PAK_RAM_SIZE,
            ))),
            CoprocessorId::SuperFx2 => Self::SuperFx(Box::new(SuperFx::new(
                SuperFxVariant::Gsu2,
                MAX_GAME_PAK_RAM_SIZE,
            ))),
            CoprocessorId::Cx4 => Self::Cx4(Box::default()),
            CoprocessorId::Sdd1 => Self::Sdd1(Box::default()),
            CoprocessorId::Obc1 => Self::Obc1(Box::default()),
        }
    }

    /// Returns the [`CoprocessorId`] of the active variant.
    pub fn id(&self) -> CoprocessorId {
        match self {
            Self::Dsp1(c) => match c.variant() {
                Dsp1Variant::Dsp1 => CoprocessorId::Dsp1,
                Dsp1Variant::Dsp1B => CoprocessorId::Dsp1B,
            },
            Self::Dsp2(_) => CoprocessorId::Dsp2,
            Self::Dsp3(_) => CoprocessorId::Dsp3,
            Self::Dsp4(_) => CoprocessorId::Dsp4,
            Self::SuperFx(c) => match c.variant() {
                SuperFxVariant::Gsu1 => CoprocessorId::SuperFx1,
                SuperFxVariant::Gsu2 => CoprocessorId::SuperFx2,
            },
            Self::Cx4(_) => CoprocessorId::Cx4,
            Self::Sdd1(_) => CoprocessorId::Sdd1,
            Self::Obc1(_) => CoprocessorId::Obc1,
        }
    }

    /// Resets the active coprocessor.
    pub fn reset(&mut self) {
        match self {
            Self::Dsp1(c) => c.reset(),
            Self::Dsp2(c) => c.reset(),
            Self::Dsp3(c) => c.reset(),
            Self::Dsp4(c) => c.reset(),
            Self::SuperFx(c) => c.reset(),
            Self::Cx4(c) => c.reset(),
            Self::Sdd1(c) => c.reset(),
            Self::Obc1(c) => c.reset(),
        }
    }

    /// Attaches an optional BYO 8 KiB uPD77C25 firmware blob when the active chip is DSP-1..4.
    /// Returns `Ok(true)` if attached, `Ok(false)` for non-uPD77C25 chips.
    pub fn attach_upd77c25_firmware(&mut self, rom: &[u8]) -> Result<bool, FirmwareError> {
        match self {
            Self::Dsp1(c) => {
                c.attach_firmware(rom)?;
                Ok(true)
            }
            Self::Dsp2(c) => {
                c.attach_firmware(rom)?;
                Ok(true)
            }
            Self::Dsp3(c) => {
                c.attach_firmware(rom)?;
                Ok(true)
            }
            Self::Dsp4(c) => {
                c.attach_firmware(rom)?;
                Ok(true)
            }
            _ => Ok(false),
        }
    }

    /// Detaches any BYO uPD77C25 firmware, reverting DSP-1..4 back to clean-room HLE.
    pub fn detach_upd77c25_firmware(&mut self) {
        match self {
            Self::Dsp1(c) => c.detach_firmware(),
            Self::Dsp2(c) => c.detach_firmware(),
            Self::Dsp3(c) => c.detach_firmware(),
            Self::Dsp4(c) => c.detach_firmware(),
            _ => {}
        }
    }

    /// Returns `true` if the active coprocessor is running BYO uPD77C25 LLE firmware.
    pub fn is_lle_active(&self) -> bool {
        match self {
            Self::Dsp1(c) => c.is_lle_active(),
            Self::Dsp2(c) => c.is_lle_active(),
            Self::Dsp3(c) => c.is_lle_active(),
            Self::Dsp4(c) => c.is_lle_active(),
            _ => false,
        }
    }

    /// Advances the active coprocessor by `master_cycles` (21.477 MHz SNES master clock).
    #[inline]
    pub fn step(&mut self, master_cycles: u32, rom: &[u8]) {
        match self {
            // uPD77C25 runs at ~8 MHz (~3/8 of 21.477 MHz master clock).
            Self::Dsp1(c) => c.step((master_cycles * 3) >> 3),
            Self::Dsp2(c) => c.step((master_cycles * 3) >> 3),
            Self::Dsp3(c) => c.step((master_cycles * 3) >> 3),
            Self::Dsp4(c) => c.step((master_cycles * 3) >> 3),
            Self::SuperFx(c) => {
                let _ = c.step(master_cycles, rom);
            }
            Self::Cx4(c) => c.step(master_cycles),
            Self::Sdd1(_) | Self::Obc1(_) => {}
        }
    }

    /// Returns `true` if the coprocessor is asserting an IRQ line to the SNES main CPU.
    #[inline]
    pub fn irq_pending(&self) -> bool {
        match self {
            Self::SuperFx(c) => c.irq_pending(),
            _ => false,
        }
    }

    /// Produces a structured register inspection snapshot for TUI/Web debug panels.
    pub fn debug_registers(&self) -> Vec<RegisterEntry> {
        match self {
            Self::Dsp1(c) => c.debug_registers(),
            Self::Dsp2(c) => c.debug_registers(),
            Self::Dsp3(c) => c.debug_registers(),
            Self::Dsp4(c) => c.debug_registers(),
            Self::SuperFx(c) => c.debug_registers(),
            Self::Cx4(c) => c.debug_registers(),
            Self::Sdd1(c) => c.debug_registers(),
            Self::Obc1(c) => c.debug_registers(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_all_8_coprocessors_unified_serde_and_debug_snapshots() {
        let all_ids = [
            CoprocessorId::Dsp1,
            CoprocessorId::Dsp1B,
            CoprocessorId::Dsp2,
            CoprocessorId::Dsp3,
            CoprocessorId::Dsp4,
            CoprocessorId::SuperFx1,
            CoprocessorId::SuperFx2,
            CoprocessorId::Cx4,
            CoprocessorId::Sdd1,
            CoprocessorId::Obc1,
        ];

        for id in all_ids {
            let mut coproc = SnesCoprocessor::from_id(id);
            assert_eq!(coproc.id(), id);
            assert!(!coproc.debug_registers().is_empty());

            // Postcard SaveState round-trip
            let packed = postcard::to_allocvec(&coproc).unwrap();
            let unpacked: SnesCoprocessor = postcard::from_bytes(&packed).unwrap();
            assert_eq!(coproc, unpacked);

            // JSON debug round-trip
            let json = serde_json::to_string(&coproc).unwrap();
            let from_json: SnesCoprocessor = serde_json::from_str(&json).unwrap();
            assert_eq!(coproc, from_json);

            coproc.reset();
            assert_eq!(coproc.id(), id);
        }
    }

    #[test]
    fn test_unified_byo_firmware_slot_handling() {
        let fake_fw = alloc::vec![0u8; UPD77C25_FIRMWARE_BYTES];

        for id in [
            CoprocessorId::Dsp1,
            CoprocessorId::Dsp1B,
            CoprocessorId::Dsp2,
            CoprocessorId::Dsp3,
            CoprocessorId::Dsp4,
        ] {
            let mut chip = SnesCoprocessor::from_id(id);
            assert!(!chip.is_lle_active());
            assert_eq!(chip.attach_upd77c25_firmware(&fake_fw), Ok(true));
            assert!(chip.is_lle_active());
            // SaveState round-trip while LLE is attached
            let packed = postcard::to_allocvec(&chip).unwrap();
            let unpacked: SnesCoprocessor = postcard::from_bytes(&packed).unwrap();
            assert_eq!(chip, unpacked);
            chip.detach_upd77c25_firmware();
            assert!(!chip.is_lle_active());
        }

        let mut obc = SnesCoprocessor::from_id(CoprocessorId::Obc1);
        assert_eq!(obc.attach_upd77c25_firmware(&fake_fw), Ok(false));
    }
}
