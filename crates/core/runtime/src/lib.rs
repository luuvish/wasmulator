// SPDX-License-Identifier: MIT
//! Shared high-performance runtime building blocks for all wasmulator system engines and hosts.

pub mod audio_drc;
pub mod cheat;
pub mod cow_storage;
pub mod fastmem;
pub mod hash;
pub mod movie;
pub mod rewind;
pub mod savestate;
pub mod scheduler;
pub mod storage;

pub use audio_drc::{DrcConfig, DrcResampler, DrcResamplerSnapshot, SINC_PHASES, SINC_TAPS};
pub use cheat::{
    AmigaCheatDecoder, ArdsCheatDecoder, AtariCheatDecoder, C64CheatDecoder, CheatEngine,
    ColecoCheatDecoder, CpsCheatDecoder, CwCheatCmp, CwCheatDecoder, CwCheatOp, CwCheatProgram,
    DcCodeBreakerCondOp, DcCodeBreakerDecoder, DcCodeBreakerOp, DcCodeBreakerProgram,
    DosCheatDecoder, FmTownsCheatDecoder, GbGameGenieDecoder, GbGameSharkDecoder, GbaCheatDecoder,
    LynxCheatDecoder, McdActionReplayCondOp, McdActionReplayDecoder, McdActionReplayOp,
    McdActionReplayProgram, MdGameGenieDecoder, MdParDecoder, N64GameSharkCondOp,
    N64GameSharkDecoder, N64GameSharkOp, N64GameSharkProgram, NeoGeoCheatDecoder,
    NesGameGenieDecoder, NgpCheatDecoder, ProActionReplayDecoder, PsxGameSharkCmp,
    PsxGameSharkDecoder, PsxGameSharkOp, PsxGameSharkProgram, RamCandidate, RamSearcher,
    RawCheatDecoder, SaturnActionReplayCondOp, SaturnActionReplayDecoder, SaturnActionReplayOp,
    SaturnActionReplayProgram, SearchFilter, SearchWidth, Sega32xActionReplayCondOp,
    Sega32xActionReplayDecoder, Sega32xActionReplayOp, Sega32xActionReplayProgram,
    SmsGameGenieDecoder, SmsParDecoder, SnesGameGenieDecoder, VbCheatDecoder, WsCheatDecoder,
    AMIGA_CHEAT_REGION_CHIP_RAM, AMIGA_CHEAT_REGION_FAST_RAM, AMIGA_CHEAT_REGION_SLOW_RAM,
    AMIGA_CHIP_RAM_BASE, AMIGA_CHIP_RAM_END, AMIGA_CHIP_RAM_MASK, AMIGA_FAST_RAM_BASE,
    AMIGA_FAST_RAM_END, AMIGA_FAST_RAM_MAX_OFFSET, AMIGA_SLOW_RAM_BASE, AMIGA_SLOW_RAM_END,
    AMIGA_SLOW_RAM_MAX_OFFSET, ATARI_7800_WORK_RAM_BASE, ATARI_7800_WORK_RAM_END,
    ATARI_CART_RAM_BASE, ATARI_CART_RAM_END, ATARI_CART_RAM_MASK, ATARI_CHEAT_REGION_CART_RAM,
    ATARI_CHEAT_REGION_RAM, ATARI_RIOT_RAM_BASE, ATARI_RIOT_RAM_END, ATARI_RIOT_RAM_MASK,
    ATARI_ROM_MAX_ADDR, ATARI_WORK_RAM_MAX_ADDR, C64_CHEAT_REGION_RAM, C64_RAM_MAX_ADDR,
    COLECO_BASE_RAM_BASE, COLECO_BASE_RAM_END, COLECO_BASE_RAM_MASK, COLECO_CHEAT_REGION_RAM,
    COLECO_RAM_MAX_ADDR, COLECO_ROM_BASE, COLECO_ROM_MAX_ADDR, CPS_CHEAT_REGION_M68K_WRAM,
    CPS_CHEAT_REGION_Z80_RAM, CPS_WORK_RAM_BASE, CPS_WORK_RAM_END, CPS_WORK_RAM_MASK,
    CPS_Z80_RAM_MASK, DC_MAIN_RAM_MASK, DOS_CHEAT_REGION_RAM, DOS_RAM_MAX_ADDR,
    FMTOWNS_CHEAT_REGION_RAM, FMTOWNS_RAM_MAX_ADDR, GB_CHEAT_REGION_RAM, GB_CHEAT_REGION_SRAM,
    LYNX_CHEAT_REGION_RAM, LYNX_RAM_MAX_ADDR, LYNX_ROM_MAX_ADDR, MCD_CHEAT_REGION_MAIN_WRAM,
    MCD_CHEAT_REGION_PRG_RAM, MCD_CHEAT_REGION_WORD_RAM, MCD_PRG_RAM_BASE, MCD_PRG_RAM_END,
    MCD_PRG_RAM_MASK, MCD_WORD_RAM_MAIN_BASE, MCD_WORD_RAM_MAIN_END, MCD_WORD_RAM_MASK,
    MCD_WORD_RAM_SUB_1M_BASE, MCD_WORD_RAM_SUB_1M_END, MCD_WORD_RAM_SUB_BASE, MCD_WORD_RAM_SUB_END,
    MD_GAME_GENIE_ALPHABET, MD_ROM_MAX_ADDR, MD_WORK_RAM_BASE, MD_WORK_RAM_MASK, N64_RDRAM_MASK,
    NEOGEO_CHEAT_REGION_M68K_WRAM, NEOGEO_CHEAT_REGION_Z80_RAM, NEOGEO_WORK_RAM_BASE,
    NEOGEO_WORK_RAM_END, NEOGEO_WORK_RAM_MASK, NEOGEO_Z80_RAM_BASE, NEOGEO_Z80_RAM_END,
    NEOGEO_Z80_RAM_MASK, NGP_CHEAT_REGION_MAIN_RAM, NGP_CHEAT_REGION_Z80_RAM, NGP_MAIN_RAM_BASE,
    NGP_MAIN_RAM_END, NGP_MAIN_RAM_MAX_OFFSET, NGP_Z80_RAM_BASE, NGP_Z80_RAM_END, NGP_Z80_RAM_MASK,
    PSP_USER_RAM_BASE, PSX_MAIN_RAM_MASK, SATURN_CHEAT_REGION_WRAM_H, SATURN_CHEAT_REGION_WRAM_L,
    SATURN_WORK_RAM_H_BASE, SATURN_WORK_RAM_L_BASE, SATURN_WORK_RAM_MASK,
    SEGA32X_CHEAT_REGION_M68K_WRAM, SEGA32X_CHEAT_REGION_SDRAM, SEGA32X_SDRAM_BASE,
    SEGA32X_SDRAM_END, SEGA32X_SDRAM_MASK, SMS_ROM_MAX_ADDR, SMS_WORK_RAM_END, SMS_WORK_RAM_MASK,
    SMS_WORK_RAM_START, VB_CHEAT_REGION_SRAM, VB_CHEAT_REGION_WRAM, VB_SRAM_BASE, VB_SRAM_END,
    VB_SRAM_MASK, VB_WRAM_BASE, VB_WRAM_END, VB_WRAM_MASK, WS_CHEAT_REGION_RAM,
    WS_CHEAT_REGION_SRAM, WS_RAM_MASK, WS_SRAM_BASE, WS_SRAM_END, WS_SRAM_MASK,
};
pub use cow_storage::{
    CowBlockStorage, WcovHeader, DEFAULT_COW_BLOCK_SIZE, LARGE_COW_BLOCK_SIZE, MAX_COW_BLOCK_SIZE,
    MIN_COW_BLOCK_SIZE, WCOV_FLAG_LZ4_COMPRESSED, WCOV_FORMAT_VERSION, WCOV_HEADER_LEN, WCOV_MAGIC,
    WCOV_MAX_UNCOMPRESSED_BYTES,
};
pub use fastmem::{
    DirtyPageBitset, FastmemPageTable, PageEntry, PageKind, PAGE_MASK, PAGE_SHIFT, PAGE_SIZE,
};
pub use hash::{crc32c, sha256, xxhash64, Crc32cHasher, Sha256};
pub use movie::{
    export_jsonl, import_jsonl, MovieError, WmovHeader, WmovMovie, WmovPlayer, WmovRun,
    WMOV_FLAG_HAS_CHEATS, WMOV_FLAG_HAS_INITIAL_STATE, WMOV_FORMAT_VERSION, WMOV_FORMAT_VERSION_V1,
    WMOV_HEADER_LEN, WMOV_MAGIC,
};
pub use rewind::{
    RewindBuffer, RewindConfig, RewindError, RewindStats, DEFAULT_REWIND_MAX_BYTES,
    MAX_REWIND_STRIDE, MIN_REWIND_STRIDE,
};
pub use savestate::{
    decode_wmlt, encode_wmlt, load_machine_state, save_machine_state, SchemaPolicy, WmltHeader,
    WmltOptions, WMLT_CONTAINER_VERSION, WMLT_FLAG_LZ4_COMPRESSED, WMLT_HEADER_LEN, WMLT_MAGIC,
};
pub use scheduler::{EventScheduler, ScheduledEvent, SchedulerFullError, SchedulerSnapshot};
pub use storage::{
    CsoBlockStorage, LruBlockCache, LruCacheStats, DEFAULT_WASM_CACHE_BLOCKS, LRU_BLOCK_SIZE,
};
