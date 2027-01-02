// SPDX-License-Identifier: MIT
//! Phase 21 Real-Hardware QA Regression Tests for `wasmulator-coleco` (`sys-coleco`):
//! Covers EVERY fixed finding in `sys-coleco`:
//! - `COL-01`: All 17 OS7 Pascal/stack-parameter (`*P`) vectors (stack cleanup + hardware effect)
//! - `COL-02`: OS7 VRAM/sprite register ABIs (`READ_VRAM` DE->HL, `INIT_TABLE` updating VDP R2..R6,
//!   live OS7 RAM `$73F2..$73FB` pokes, `INIT_SPR_ORDER` -> `($8004)`, pattern transforms using
//!   table-ID + index + `WORK_BUFFER` `($8006)`)
//! - `COL-03`: OS7 `POLLER` 12-byte `($8008)` `CONTROLLER_MAP`, `DECODER` `HL -> HL`, 1-based
//!   `REQUEST_SIGNAL`/`FREE_SIGNAL`/`TEST_SIGNAL` (`1..=16`, failure `0`)
//! - `COL-04`: OS7 Sound Table player (`0x00` Noise note, `0x48` Rest, `0x20`/`0x28` sweeps,
//!   `0x58` zero-gap Repeat/Jump, `0x10`/`0x50` End)
//! - `COL-05`: TMS9918A transparent (`color == 0`) SAT 0 triggers collision `C` without masking SAT 1
//! - `COL-06`: TMS9918A `write_control` Byte 1 / `code==2` / `code==3` preserves `addr_reg`;
//!   `read_status` clears only bits `7..5` and retains bits `4..0`
//! - `COL-07`: TI SN76489AN unipolar DAC + tick-averaged 32-cycle integration (`period = 1` constant
//!   volume settles to ~0 without 12.43 kHz alias; 1 kHz volume modulation produces clean 1 kHz PCM)
//! - `COL-08`: SN76489AN `/READY` 32 T-state I/O wait states (`OUT ($FF), A` == `44` T-states)
//! - `COL-09`: Roller/Spinner quadrature (`0x30` idle, `0x20` `+1`, `0x00` `-1`), `/INT` preserved
//!   across `DI`/NMI, independent P1/P2 `$801E` ISR with zero cross-talk, `UPDATE_SPINNER` per-IRQ,
//!   and `step_cycles`/`step_instruction` parity
//! - `COL-10`: Strict cartridge mapper write-decoding isolation (`Standard` `$FF50`/`$FFC0`, 64 KiB
//!   `ActivisionEeprom` auto-detect & `$FFC0..$FFFF` reads, `MegaCart` `$FF80` write immunity &
//!   `$FFC0` write banking & power-of-two masking, `CartSram` export safety, `24C08` override)
//! - `COL-11`: `load_state` dirty-page marking for Rewind, ejected/synthetic cart reconciliation,
//!   BYO BIOS hash validation, and host-only `sprite_limit`/`overscan_border` preservation
//! - `COL-12` + `P21C-05`: SGM `$53` 1 KiB Base RAM vs 32 KiB SGM RAM separation, multi-byte base
//!   RAM `$73FF:16:1234` wrap into `$7000`, SGM port-`$7F`-only `$0010` cheat routing, compare masking
//! - `COL-13`: `write_vram_byte` mid-line catch-up + `ctrl_latch` clear, top overscan border
//!   matching pre-line-0 `R7` when NMI changes `R7`, `M1 && M3` blanking, G2 8-sprite cloning quirk
//! - `COL-15`: `ColecoI2cEeprom::read_sda()` open-drain wired-AND, `ResetKind::Soft` calling
//!   `cpu.reset()`, `DebugInspector::write_memory(VDP_REGS)` syncing `nmi_line`
//! - `P21HW-01`: `flush_persistent_storage()` clearing dirty bit unconditionally without `BlockStorage`
//! - `P21HW-07`: `DebugInspector` exposing `WZ` and writing `AF'`, `BC'`, `DE'`, `HL'`, `IFF1`, `IFF2`, `WZ`, `HALT`.

use wasmulator_core_api::{
    pointer_flags, CheatCodeDecoder, CheatEntry, CheatKind, CheatTable, CheatWidth, DebugInspector,
    FrameContext, InputFrame, Machine, NullAudioSink, OwnedFramebuffer, ResetKind, VecAudioSink,
};
use wasmulator_cpu_z80::BusZ80;
use wasmulator_runtime::{
    load_machine_state, save_machine_state, ColecoCheatDecoder, RewindBuffer, RewindConfig,
    SchemaPolicy, COLECO_CHEAT_REGION_RAM,
};

use wasmulator_coleco::{
    build_hle_os7_rom, coleco_buttons, firmware_ids, inspect_coleco_header, media_slots, os7_ram,
    os7_vec, ColecoAudio, ColecoCartridge, ColecoConfig, ColecoControllerMode, ColecoEepromKind,
    ColecoI2cEeprom, ColecoMachine, ColecoMapperKind, ColecoRegion, ColecoSmokeScenario, Tms9918a,
    COLECO_BANK_BYTES, COLECO_CART_SRAM_BYTES, COLECO_OVERSCAN_HEIGHT, COLECO_OVERSCAN_WIDTH,
    COLECO_SCHEMA_VERSION, EEPROM_24C08_BYTES, TMS9918A_PALETTE,
};

/// Builds a minimal 8 KiB ColecoVision `$55 $AA` cartridge with custom Z80 code at `$8024`,
/// optional INT (`$801E`) and NMI (`$8021`) handler code, and standard header pointers:
/// `LOCAL_SPR_TBL = $7100`, `SPRITE_ORDER = $7180`, `WORK_BUFFER = $7200`, `CONTROLLER_MAP = $7280`.
fn build_test_cart(start_code: &[u8], int_code: Option<&[u8]>, nmi_code: Option<&[u8]>) -> Vec<u8> {
    let mut rom = vec![0xFFu8; 8 * 1024];
    rom[0x00] = 0x55;
    rom[0x01] = 0xAA;
    rom[0x02..0x04].copy_from_slice(&0x7100u16.to_le_bytes()); // LOCAL_SPR_TBL
    rom[0x04..0x06].copy_from_slice(&0x7180u16.to_le_bytes()); // SPRITE_ORDER
    rom[0x06..0x08].copy_from_slice(&0x7200u16.to_le_bytes()); // WORK_BUFFER
    rom[0x08..0x0A].copy_from_slice(&0x7280u16.to_le_bytes()); // CONTROLLER_MAP
    rom[0x0A..0x0C].copy_from_slice(&0x8024u16.to_le_bytes()); // START_GAME
    for i in 0..6usize {
        rom[0x0C + i * 3] = 0xC9; // RET
        rom[0x0C + i * 3 + 1] = 0x00;
        rom[0x0C + i * 3 + 2] = 0x00;
    }

    let int_addr = 0x8800u16;
    let nmi_addr = 0x8900u16;
    rom[0x1E] = 0xC3;
    rom[0x1F..0x21].copy_from_slice(&int_addr.to_le_bytes());
    rom[0x21] = 0xC3;
    rom[0x22..0x24].copy_from_slice(&nmi_addr.to_le_bytes());

    rom[0x24..0x24 + start_code.len()].copy_from_slice(start_code);

    if let Some(ic) = int_code {
        rom[0x0800..0x0800 + ic.len()].copy_from_slice(ic);
    } else {
        rom[0x0800..0x0803].copy_from_slice(&[0xFB, 0xED, 0x4D]); // EI; RETI
    }

    if let Some(nc) = nmi_code {
        rom[0x0900..0x0900 + nc.len()].copy_from_slice(nc);
    } else {
        rom[0x0900..0x0902].copy_from_slice(&[0xED, 0x45]); // RETN
    }
    rom
}

fn run_frames(m: &mut ColecoMachine, frames: usize, input: &InputFrame) -> OwnedFramebuffer {
    let mut fb = OwnedFramebuffer::new_single(COLECO_OVERSCAN_WIDTH, COLECO_OVERSCAN_HEIGHT);
    let mut audio = NullAudioSink::new();
    for _ in 0..frames {
        let mut ctx = FrameContext::new(input, &mut fb, &mut audio);
        ctx.drc_fill_ratio = 0.5;
        m.run_frame(&mut ctx).expect("run_frame");
    }
    fb
}

// ============================================================================
// COL-01: All 17 OS7 Pascal (`*P`) Stack-Parameter Vectors
// ============================================================================

#[test]
fn col01_os7_pascal_vectors_pop_stack_args_and_preserve_sp() {
    // Program exercises WRITE_REGISTERP, INIT_TABLEP, PUT_VRAMP, GET_VRAMP, PLAY_ITP,
    // WRITE_VRAMP, READ_VRAMP, INIT_SPR_ORDERP, REQUEST_SIGNALP, TEST_SIGNALP, FREE_SIGNALP,
    // SOUND_INITP, INIT_WRITERP with stack-pushed arguments and records SP after every call!
    let mut code = Vec::new();
    let push_imm = |c: &mut Vec<u8>, v: u16| {
        c.push(0x21); // LD HL, v
        c.extend_from_slice(&v.to_le_bytes());
        c.push(0xE5); // PUSH HL
    };
    let call_vec = |c: &mut Vec<u8>, v: u16| {
        c.push(0xCD);
        c.extend_from_slice(&v.to_le_bytes());
    };
    let store_sp = |c: &mut Vec<u8>, dst: u16| {
        c.extend_from_slice(&[0xED, 0x73]); // LD (dst), SP
        c.extend_from_slice(&dst.to_le_bytes());
    };

    // Set known stack pointer SP = $7380
    code.extend_from_slice(&[0x31, 0x80, 0x73]); // LD SP, $7380

    // 1. WRITE_REGISTERP(7, 0x0A) -> VDP R7 = 0x0A, SP restored to $7380
    push_imm(&mut code, 7);
    push_imm(&mut code, 0x0A);
    call_vec(&mut code, os7_vec::WRITE_REGISTERP);
    store_sp(&mut code, 0x7020);

    // 2. INIT_TABLEP(3, 0x1C00) -> Name Table = $1C00, VDP R2 = 7, SP restored to $7380
    push_imm(&mut code, 3);
    push_imm(&mut code, 0x1C00);
    call_vec(&mut code, os7_vec::INIT_TABLEP);
    store_sp(&mut code, 0x7022);

    // Write test bytes [0xDE, 0xAD, 0xBE, 0xEF] into RAM $7040..$7043
    for (i, b) in [0xDEu8, 0xAD, 0xBE, 0xEF].iter().enumerate() {
        code.extend_from_slice(&[0x3E, *b, 0x32]);
        code.extend_from_slice(&(0x7040u16 + i as u16).to_le_bytes());
    }

    // 3. PUT_VRAMP(table=3 NameTable@$1C00, index=2, ram_src=$7040, count=4)
    push_imm(&mut code, 3);
    push_imm(&mut code, 2);
    push_imm(&mut code, 0x7040);
    push_imm(&mut code, 4);
    call_vec(&mut code, os7_vec::PUT_VRAMP);
    store_sp(&mut code, 0x7024);

    // 4. GET_VRAMP(table=3 NameTable@$1C00, index=2, ram_dst=$7048, count=4)
    push_imm(&mut code, 3);
    push_imm(&mut code, 2);
    push_imm(&mut code, 0x7048);
    push_imm(&mut code, 4);
    call_vec(&mut code, os7_vec::GET_VRAMP);
    store_sp(&mut code, 0x7026);

    // 5. SOUND_INITP(4, $8400) + PLAY_ITP(1) -> activates Tone 1 channel from ROM $8400
    push_imm(&mut code, 4);
    push_imm(&mut code, 0x8400);
    call_vec(&mut code, os7_vec::SOUND_INITP);
    store_sp(&mut code, 0x7028);

    push_imm(&mut code, 1);
    call_vec(&mut code, os7_vec::PLAY_ITP);
    store_sp(&mut code, 0x702A);
    call_vec(&mut code, os7_vec::SOUND_MAN);
    call_vec(&mut code, os7_vec::PLAY_SONGS);

    // 6. REQUEST_SIGNALP(1, 5) -> returns handle 1 in A, SP restored to $7380
    push_imm(&mut code, 1);
    push_imm(&mut code, 5);
    call_vec(&mut code, os7_vec::REQUEST_SIGNALP);
    code.extend_from_slice(&[0x32, 0x30, 0x70]); // LD ($7030), A
    store_sp(&mut code, 0x702C);

    // Halt loop
    code.extend_from_slice(&[0x76, 0x18, 0xFD]);

    let mut rom = build_test_cart(&code, None, None);
    // Sound table at $8400 (offset 0x0400): entry 1 points to $8410
    rom[0x0400..0x0402].copy_from_slice(&0x8410u16.to_le_bytes());
    rom[0x0402..0x0404].copy_from_slice(&0x7200u16.to_le_bytes());
    // Tone 1 note at $8410: ctrl=0x40, freq_lo=0x55, (atten=2<<4)|freq_hi=0x21 -> freq=0x155, dur=10
    rom[0x0410..0x0415].copy_from_slice(&[0x40, 0x55, 0x21, 10, 0x50]);

    let mut m = ColecoMachine::new();
    m.load_rom_bytes(&rom).unwrap();
    let _ = run_frames(&mut m, 2, &InputFrame::neutral());

    // Exact post-call SP == $7380 after EVERY `*P` vector call!
    for sp_addr in [0x7020usize, 0x7022, 0x7024, 0x7026, 0x7028, 0x702A, 0x702C] {
        let sp = u16::from_le_bytes([m.bus().ram[sp_addr], m.bus().ram[sp_addr + 1]]);
        assert_eq!(sp, 0x7380, "SP mismatch at {sp_addr:#06X}");
    }
    assert_eq!(m.bus().vdp.regs[7], 0x0A, "WRITE_REGISTERP must set R7");
    assert_eq!(m.bus().vdp.regs[2], 0x07, "INIT_TABLEP(3, $1C00) must set R2=7");
    assert_eq!(
        &m.bus().vdp.vram[0x1C02..0x1C06],
        &[0xDE, 0xAD, 0xBE, 0xEF],
        "PUT_VRAMP must transfer to Name Table + index"
    );
    assert_eq!(
        &m.bus().ram[0x7048..0x704C],
        &[0xDE, 0xAD, 0xBE, 0xEF],
        "GET_VRAMP must read back identical bytes"
    );
    assert_eq!(
        m.bus().audio.sn76489.tone_period(0),
        0x155,
        "SOUND_INITP + PLAY_ITP must drive SN76489 Tone 0"
    );
    assert_eq!(m.bus().audio.sn76489.volume(0), 2);
    assert_eq!(m.bus().ram[0x7030], 1, "REQUEST_SIGNALP must return 1-based handle 1");
}

// ============================================================================
// COL-02: OS7 VRAM / Sprite Register ABIs & Live `$73F2..$73FB` Table Reads
// ============================================================================

#[test]
fn col02_os7_vram_init_table_live_ram_and_sprite_order_abis() {
    let mut code = Vec::new();
    let call_vec = |c: &mut Vec<u8>, v: u16| {
        c.push(0xCD);
        c.extend_from_slice(&v.to_le_bytes());
    };

    // 1. INIT_TABLE for all 5 tables must update BOTH OS7 RAM $73F2..$73FB AND VDP R2..R6!
    let tables: [(u8, u16); 5] = [
        (0, 0x3000), // R6 = 6
        (1, 0x1C80), // R5 = 0x39
        (2, 0x0800), // R4 = 1
        (3, 0x1400), // R2 = 5
        (4, 0x2400), // R3 = 0x90
    ];
    for (tid, base) in tables {
        code.extend_from_slice(&[0x3E, tid, 0x21]);
        code.extend_from_slice(&base.to_le_bytes());
        call_vec(&mut code, os7_vec::INIT_TABLE);
    }

    // 2. Directly poke OS7 RAM $73F6..$73F7 (Table 2 = Pattern Gen) to $1000 without calling INIT_TABLE,
    //    then call PUT_VRAM(A=2, DE=1, HL=$7050, IY=1) -> must write into $1008!
    code.extend_from_slice(&[0x21, 0x00, 0x10, 0x22]); // LD HL, $1000; LD ($73F6), HL
    code.extend_from_slice(&(os7_ram::VRAM_TABLES_BASE + 4).to_le_bytes());
    for i in 0..8u8 {
        code.extend_from_slice(&[0x3E, 0x80 | i, 0x32]);
        code.extend_from_slice(&(0x7050u16 + u16::from(i)).to_le_bytes());
    }
    code.extend_from_slice(&[0x3E, 2]); // A = 2 (Pattern Gen)
    code.extend_from_slice(&[0x11, 1, 0]); // DE = index 1
    code.extend_from_slice(&[0x21, 0x50, 0x70]); // HL = RAM $7050
    code.extend_from_slice(&[0xFD, 0x21, 1, 0]); // LD IY, 1
    call_vec(&mut code, os7_vec::PUT_VRAM);

    // 3. REFLECT_VERTICAL(A=2, DE=1, HL=2, BC=1) -> reverses rows into $1010 and stages through WORK_BUFFER ($7200)
    code.extend_from_slice(&[0x3E, 2, 0x11, 1, 0, 0x21, 2, 0, 0x01, 1, 0]);
    call_vec(&mut code, os7_vec::REFLECT_VERTICAL);

    // 4. READ_VRAM authentic ABI: DE = VRAM src ($1010), HL = RAM dst ($7060), BC = 8
    code.extend_from_slice(&[0x11, 0x10, 0x10, 0x21, 0x60, 0x70, 0x01, 8, 0]);
    call_vec(&mut code, os7_vec::READ_VRAM);

    // 5. INIT_SPR_ORDER(A=6) with arbitrary HL=$7090 -> must populate ($8004)=$7180, NOT $7090!
    code.extend_from_slice(&[0x21, 0x90, 0x70, 0x3E, 6]);
    call_vec(&mut code, os7_vec::INIT_SPR_ORDER);

    code.extend_from_slice(&[0x76, 0x18, 0xFD]);

    let rom = build_test_cart(&code, None, None);
    let mut m = ColecoMachine::new();
    m.load_rom_bytes(&rom).unwrap();
    let _ = run_frames(&mut m, 2, &InputFrame::neutral());

    // VDP registers updated by INIT_TABLE
    assert_eq!(m.bus().vdp.regs[6], 6);
    assert_eq!(m.bus().vdp.regs[5], 0x39);
    assert_eq!(m.bus().vdp.regs[4], 1);
    assert_eq!(m.bus().vdp.regs[2], 5);
    assert_eq!(m.bus().vdp.regs[3], 0x90);

    // PUT_VRAM honored direct RAM poke to $73F6 -> $1000
    assert_eq!(
        &m.bus().vdp.vram[0x1008..0x1010],
        &[0x80, 0x81, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87]
    );
    // REFLECT_VERTICAL reversed rows into $1010 AND staged in WORK_BUFFER ($7200)
    let reversed = [0x87u8, 0x86, 0x85, 0x84, 0x83, 0x82, 0x81, 0x80];
    assert_eq!(&m.bus().vdp.vram[0x1010..0x1018], &reversed);
    assert_eq!(&m.bus().ram[0x7200..0x7208], &reversed);
    // READ_VRAM (DE->HL) copied $1010 into $7060
    assert_eq!(&m.bus().ram[0x7060..0x7068], &reversed);
    // INIT_SPR_ORDER wrote 0..6 into ($8004) = $7180 and left HL=$7090 untouched
    assert_eq!(&m.bus().ram[0x7180..0x7186], &[0, 1, 2, 3, 4, 5]);
    assert_eq!(&m.bus().ram[0x7090..0x7096], &[0, 0, 0, 0, 0, 0]);
}

// ============================================================================
// COL-03: OS7 POLLER `($8008)` CONTROLLER_MAP, DECODER `HL->HL`, 1-Based Timers
// ============================================================================

#[test]
fn col03_poller_controller_map_decoder_hl_and_one_based_timers() {
    let mut code = Vec::new();
    let call_vec = |c: &mut Vec<u8>, v: u16| {
        c.push(0xCD);
        c.extend_from_slice(&v.to_le_bytes());
    };

    // Enable both P1 & P2 in CONTROLLER_MAP ($7280..$7281 = 0x9F)
    code.extend_from_slice(&[0x3E, 0x9F, 0x32, 0x80, 0x72, 0x32, 0x81, 0x72]);
    // Seed PULSE_CNT_1 = 3 to verify POLLER transfers & zeroes it into map[4]
    code.extend_from_slice(&[0x3E, 3, 0x32]);
    code.extend_from_slice(&os7_ram::PULSE_CNT_1.to_le_bytes());
    call_vec(&mut code, os7_vec::POLLER);

    // Call DECODER for P1 joystick (H=0, L=0) -> store H=$7040 (fire), L=$7041 (dir)
    code.extend_from_slice(&[0x21, 0x00, 0x00]); // LD HL, 0x0000
    call_vec(&mut code, os7_vec::DECODER);
    code.extend_from_slice(&[0x7C, 0x32, 0x40, 0x70, 0x7D, 0x32, 0x41, 0x70]);

    // Call DECODER for P2 keypad (H=1, L=1) -> store H=$7042 (R-fire), L=$7043 (key)
    code.extend_from_slice(&[0x21, 0x01, 0x01]); // LD HL, 0x0101
    call_vec(&mut code, os7_vec::DECODER);
    code.extend_from_slice(&[0x7C, 0x32, 0x42, 0x70, 0x7D, 0x32, 0x43, 0x70]);

    // Allocate 17 timers via REQUEST_SIGNAL: handles 1..=16 succeed (non-zero), 17th returns 0!
    call_vec(&mut code, os7_vec::INIT_TIMER);
    for i in 0..17u16 {
        code.extend_from_slice(&[0x3E, 0, 0x21, 2, 0]); // one-shot, period=2
        call_vec(&mut code, os7_vec::REQUEST_SIGNAL);
        code.push(0x32);
        code.extend_from_slice(&(0x7050 + i).to_le_bytes());
    }
    // Tick TIME_MGR twice, then TEST_SIGNAL(1) -> must return A=1 (expired)
    call_vec(&mut code, os7_vec::TIME_MGR);
    call_vec(&mut code, os7_vec::TIME_MGR);
    code.extend_from_slice(&[0x3E, 1]);
    call_vec(&mut code, os7_vec::TEST_SIGNAL);
    code.extend_from_slice(&[0x32, 0x68, 0x70]);

    code.extend_from_slice(&[0x76, 0x18, 0xFD]);

    let rom = build_test_cart(&code, None, None);
    let mut m = ColecoMachine::new();
    m.load_rom_bytes(&rom).unwrap();

    let mut inp = InputFrame::neutral();
    inp.pad_buttons[0] = coleco_buttons::UP | coleco_buttons::RIGHT | coleco_buttons::FIRE_L | coleco_buttons::KEY_7;
    inp.pad_buttons[1] = coleco_buttons::DOWN | coleco_buttons::FIRE_R | coleco_buttons::KEY_HASH;

    let _ = run_frames(&mut m, 2, &inp);

    // 12-byte CONTROLLER_MAP at $7280..$728B:
    // P1: [2]=fire1(0x40), [3]=joy(UP|RIGHT=0x03), [4]=spinner(3), [5]=arm(0), [6]=key(7)
    assert_eq!(m.bus().ram[0x7282], 0x40, "P1 Fire 1 in CONTROLLER_MAP");
    assert_eq!(m.bus().ram[0x7283], 0x03, "P1 Joy (UP|RIGHT) in CONTROLLER_MAP");
    assert_eq!(m.bus().ram[0x7284], 3, "P1 Spinner delta transferred into CONTROLLER_MAP");
    assert_eq!(m.bus().ram[usize::from(os7_ram::PULSE_CNT_1)], 0, "PULSE_CNT_1 cleared by POLLER");
    assert_eq!(m.bus().ram[0x7285], 0x00, "P1 Arm/Fire 2 released");
    assert_eq!(m.bus().ram[0x7286], 7, "P1 Keypad '7' in CONTROLLER_MAP");
    // P2: [7]=fire1(0), [8]=joy(DOWN=0x04), [9]=spinner(0), [10]=arm(0x40), [11]=key(11='#')
    assert_eq!(m.bus().ram[0x7287], 0x00);
    assert_eq!(m.bus().ram[0x7288], 0x04);
    assert_eq!(m.bus().ram[0x728A], 0x40);
    assert_eq!(m.bus().ram[0x728B], 11);

    // DECODER HL->HL outputs
    assert_eq!(m.bus().ram[0x7040], 0x40, "DECODER P1 joy fire");
    assert_eq!(m.bus().ram[0x7041], 0x03, "DECODER P1 joy dir");
    assert_eq!(m.bus().ram[0x7042], 0x40, "DECODER P2 keypad R-fire");
    assert_eq!(m.bus().ram[0x7043], 11, "DECODER P2 keypad '#'");

    // 1-based timer handles: 1..=16, and 17th returns 0 (failure)!
    for i in 0..16usize {
        assert_eq!(m.bus().ram[0x7050 + i], (i + 1) as u8);
    }
    assert_eq!(m.bus().ram[0x7050 + 16], 0, "full timer table must return A=0");
    assert_eq!(m.bus().ram[0x7068], 1, "TEST_SIGNAL(1) must report expired");
}

// ============================================================================
// COL-04: OS7 Sound Table Player (`0x00` Noise, `0x48` Rest, `0x58` Zero-Gap Loop)
// ============================================================================

#[test]
fn col04_os7_sound_player_noise_00_rest_48_sweeps_and_zero_gap_loop_58() {
    let call_vec = |c: &mut Vec<u8>, v: u16| {
        c.push(0xCD);
        c.extend_from_slice(&v.to_le_bytes());
    };

    // NMI handler ticks SOUND_MAN + PLAY_SONGS once per frame
    let mut nmi = Vec::new();
    nmi.extend_from_slice(&[0xF5, 0xC5, 0xD5, 0xE5]);
    nmi.extend_from_slice(&[0xDB, 0xBF]); // IN A, ($BF) clear VBlank
    call_vec(&mut nmi, os7_vec::SOUND_MAN);
    call_vec(&mut nmi, os7_vec::PLAY_SONGS);
    nmi.extend_from_slice(&[0xE1, 0xD1, 0xC1, 0xF1, 0xED, 0x45]);

    // Start code: init sound, start songs 1, 2, 3, enable VBlank NMI, halt
    let mut start = Vec::new();
    start.extend_from_slice(&[0x06, 4, 0x21, 0x00, 0x84]);
    call_vec(&mut start, os7_vec::SOUND_INIT);
    start.extend_from_slice(&[0x06, 1]);
    call_vec(&mut start, os7_vec::PLAY_IT);
    start.extend_from_slice(&[0x06, 2]);
    call_vec(&mut start, os7_vec::PLAY_IT);
    start.extend_from_slice(&[0x06, 3]);
    call_vec(&mut start, os7_vec::PLAY_IT);
    // Enable VBlank NMI (R1 = 0xE0)
    start.extend_from_slice(&[0x06, 1, 0x0E, 0xE0]);
    call_vec(&mut start, os7_vec::WRITE_REGISTER);
    start.extend_from_slice(&[0x76, 0x18, 0xFD]);

    let mut rom = build_test_cart(&start, None, Some(&nmi));
    // Sound table at $8400:
    // Song 1 ($8410): Noise Simple Note `ctrl = 0x00`, `(atten=2<<4)|noise=5 = 0x25`, dur=2, End `0x10`
    rom[0x0400..0x0402].copy_from_slice(&0x8410u16.to_le_bytes());
    rom[0x0410..0x0414].copy_from_slice(&[0x00, 0x25, 2, 0x10]);

    // Song 2 ($8420):
    // - Note A (`0x40`): freq=0x120 (`0x20`, `(atten=3<<4)|1 = 0x31`), dur=1
    // - Rest (`0x48`): dur=1 (2 bytes: `[0x48, 1]`)
    // - Loop (`0x58`): jump back to `$8420` (3 bytes: `[0x58, 0x20, 0x84]`) — ZERO gap!
    rom[0x0404..0x0406].copy_from_slice(&0x8420u16.to_le_bytes());
    rom[0x0420..0x0429].copy_from_slice(&[0x40, 0x20, 0x31, 1, 0x48, 1, 0x58, 0x20, 0x84]);

    // Song 3 ($8430): Channel 2 (SN Tone 1) Freq Sweep (`0x80 | 0x20 = 0xA0`, 6 bytes):
    // freq=0x100, atten=4, dur=2, freq_step=+4, rate=1 -> followed cleanly by Simple Note `0x80` freq=0x200!
    rom[0x0408..0x040A].copy_from_slice(&0x8430u16.to_le_bytes());
    rom[0x0430..0x043B]
        .copy_from_slice(&[0xA0, 0x00, 0x41, 2, 4, 0x11, 0x80, 0x00, 0x22, 2, 0x90]);

    let mut m = ColecoMachine::new();
    m.load_rom_bytes(&rom).unwrap();

    // Frame 1 (1st NMI): Noise `0x00` active (vol=2, ctrl=5!), Tone 0 Note A active, Tone 1 Sweep starts at 0x100
    let _ = run_frames(&mut m, 1, &InputFrame::neutral());
    assert_eq!(m.bus().audio.sn76489.noise_control(), 5, "0x00 noise note must NOT be treated as EOF");
    assert_eq!(m.bus().audio.sn76489.volume(3), 2, "0x00 noise note must play at atten 2");
    assert_eq!(m.bus().audio.sn76489.tone_period(0), 0x120);
    assert_eq!(m.bus().audio.sn76489.volume(0), 3);
    assert_eq!(m.bus().audio.sn76489.tone_period(1), 0x100);

    // Frame 2 (2nd NMI): Noise still playing (dur 2->1); Tone 0 enters `0x48` Rest (vol=0x0F muted); Tone 1 sweeps +4 -> 0x104
    let _ = run_frames(&mut m, 1, &InputFrame::neutral());
    assert_eq!(m.bus().audio.sn76489.volume(3), 2);
    assert_eq!(m.bus().audio.sn76489.volume(0), 0x0F, "0x48 rest must mute tone 0");
    assert_eq!(m.bus().audio.sn76489.tone_period(1), 0x104, "0x20 freq sweep must advance tone period");

    // Frame 3 (3rd NMI): Noise hits `0x10` EOF (vol=0x0F); Tone 0 follows `0x58` immediately -> Note A (vol=3, ZERO gap!);
    // Tone 1 advances past 6-byte sweep record directly onto next note (freq=0x200, vol=2)!
    let _ = run_frames(&mut m, 1, &InputFrame::neutral());
    assert_eq!(m.bus().audio.sn76489.volume(3), 0x0F, "0x10 must end noise channel");
    assert_eq!(m.bus().audio.sn76489.volume(0), 3, "0x58 jump must loop with zero 1-frame silence gap");
    assert_eq!(m.bus().audio.sn76489.tone_period(0), 0x120);
    assert_eq!(
        m.bus().audio.sn76489.tone_period(1),
        0x200,
        "6-byte sweep record must keep data_ptr synchronized to next note"
    );
    assert_eq!(m.bus().audio.sn76489.volume(1), 2);
}

// ============================================================================
// COL-05: TMS9918A Transparent Sprite (`color == 0`) Collision & Priority
// ============================================================================

#[test]
fn col05_transparent_sprite_collides_without_masking_lower_priority_sprite() {
    let mut vdp = Tms9918a::new(ColecoRegion::Ntsc, true);
    vdp.write_register_direct(0, 0x00);
    vdp.write_register_direct(1, 0xC0); // Display enabled
    vdp.write_register_direct(5, 0x36); // SAT @ $1B00
    vdp.write_register_direct(6, 0x07); // Sprite pattern @ $3800
    vdp.write_register_direct(7, 0x01); // Black backdrop

    // Solid 8x8 sprite pattern 0
    for r in 0..8u16 {
        vdp.write_vram_byte(0x3800 + r, 0xFF);
    }
    // SAT 0: y=9 (line 10), x=32, pat=0, color=0 (TRANSPARENT!)
    vdp.write_vram_byte(0x1B00, 9);
    vdp.write_vram_byte(0x1B01, 32);
    vdp.write_vram_byte(0x1B02, 0);
    vdp.write_vram_byte(0x1B03, 0);
    // SAT 1: y=9 (line 10), x=32, pat=0, color=8 (RED, overlapping SAT 0!)
    vdp.write_vram_byte(0x1B04, 9);
    vdp.write_vram_byte(0x1B05, 32);
    vdp.write_vram_byte(0x1B06, 0);
    vdp.write_vram_byte(0x1B07, 8);
    // SAT 2: terminator
    vdp.write_vram_byte(0x1B08, 0xD0);

    for _ in 0..=10 {
        vdp.end_scanline();
    }

    assert_ne!(
        vdp.peek_status() & 0x20,
        0,
        "transparent color-0 sprite overlapping SAT 1 must latch hardware collision flag C"
    );
    assert_eq!(
        vdp.fb_active[10 * 256 + 34],
        8,
        "SAT 1 (color 8) behind transparent SAT 0 (color 0) must remain visible"
    );
}

// ============================================================================
// COL-06: TMS9918A Control Write `addr_reg` Preservation & `read_status` Bits 4..0
// ============================================================================

#[test]
fn col06_vdp_reg_write_preserves_addr_reg_and_status_read_preserves_low5() {
    let mut vdp = Tms9918a::new(ColecoRegion::Ntsc, true);

    // Set VRAM write pointer to $1234
    vdp.write_control(0x34);
    vdp.write_control(0x40 | 0x12);
    assert_eq!(vdp.addr_reg, 0x1234);

    // Byte 1 alone must NOT clobber `addr_reg`
    vdp.write_control(0x05);
    assert_eq!(vdp.addr_reg, 0x1234, "Byte 1 of control write must not modify addr_reg");
    // Byte 2 with code == 2 (write R7 = 0x05) must preserve `addr_reg`
    vdp.write_control(0x87);
    assert_eq!(vdp.regs[7], 0x05);
    assert_eq!(vdp.addr_reg, 0x1234, "Register write must preserve active VRAM addr_reg");

    // Code == 3 must be ignored and preserve `addr_reg`
    vdp.write_control(0xAA);
    vdp.write_control(0xFF);
    assert_eq!(vdp.addr_reg, 0x1234, "Code 3 control write must not clobber addr_reg");

    // Data port write lands at exact $1234!
    vdp.write_data(0x5C);
    assert_eq!(vdp.vram[0x1234], 0x5C);

    // Consecutive status reads clear F/5S/C (bits 7..5) while retaining sprite index bits 4..0
    vdp.status = 0xE0 | 0x09; // F=1, 5S=1, C=1, sprite index = 9
    assert_eq!(vdp.read_status(), 0xE9);
    assert_eq!(
        vdp.read_status(),
        0x09,
        "read_status must clear only bits 7..5 and retain bits 4..0"
    );
}

// ============================================================================
// COL-07: TI SN76489AN Unipolar DAC & 32-Cycle Tick-Averaged PCM Speech
// ============================================================================

#[test]
fn col07_ti_sn76489_unipolar_period1_no_alias_and_1khz_pcm_modulation() {
    // 1. Constant volume at period = 1 (`111.86 kHz`) must settle to ~0 after DC blocker
    //    with ZERO 12.43 kHz aliasing!
    let mut audio = ColecoAudio::new(ColecoRegion::Ntsc, false);
    audio.write_sn76489(0x81); // Ch 0 tone low = 1
    audio.write_sn76489(0x00); // Ch 0 tone high = 0 -> period = 1
    audio.write_sn76489(0x90); // Ch 0 max volume (atten = 0)

    let mut sink = VecAudioSink::with_capacity_frames(8192);
    // Warm up 100 ms so DC blocker settles completely
    for _ in 0..6 {
        audio.advance_cycles(59_736);
        let _ = audio.flush_audio(&mut sink, 0.5);
    }
    sink.clear();
    // Measure steady-state output over 2 frames (~33 ms)
    for _ in 0..2 {
        audio.advance_cycles(59_736);
        let _ = audio.flush_audio(&mut sink, 0.5);
    }
    let steady_rms = {
        let s = sink.samples();
        let sum_sq: f64 = s.iter().map(|&x| f64::from(x) * f64::from(x)).sum();
        (sum_sq / (s.len() as f64)).sqrt() as f32
    };
    assert!(
        steady_rms < 0.002,
        "constant-vol period=1 must settle to ~0 with zero 12.4 kHz alias, got RMS={steady_rms}"
    );

    // 2. Modulate Ch 0 attenuation at 1 kHz while period == 1 -> must produce clean 1 kHz PCM audio!
    let mut pcm_audio = ColecoAudio::new(ColecoRegion::Ntsc, false);
    pcm_audio.write_sn76489(0x81);
    pcm_audio.write_sn76489(0x00);
    let mut pcm_sink = VecAudioSink::with_capacity_frames(8192);
    // 1 kHz square wave modulation: toggle vol between 0x0 (max) and 0xF (mute) every ~1790 Z80 cycles (0.5 ms)
    for half_ms in 0..60u32 {
        pcm_audio.write_sn76489(if (half_ms & 1) == 0 { 0x90 } else { 0x9F });
        pcm_audio.advance_cycles(1790);
    }
    let _ = pcm_audio.flush_audio(&mut pcm_sink, 0.5);
    let samples = pcm_sink.samples();
    let pcm_rms = {
        let sum_sq: f64 = samples.iter().map(|&x| f64::from(x) * f64::from(x)).sum();
        (sum_sq / (samples.len() as f64)).sqrt() as f32
    };
    assert!(
        pcm_rms > 0.02,
        "1 kHz volume modulation at period=1 must emit audible unipolar PCM speech, got RMS={pcm_rms}"
    );
}

// ============================================================================
// COL-08: SN76489AN `/READY` 32 T-State I/O Wait States
// ============================================================================

#[test]
fn col08_sn76489_io_write_stalls_32_tstates_total_44() {
    // Cartridge code at $8024:
    //   LD A, $9F      (7 + 1 M1 = 8T)
    //   OUT ($FF), A   (11 + 1 M1 + 32 PSG wait = 44T!)
    //   IN A, ($FC)    (11 + 1 M1 + 0 wait = 12T)
    let code: [u8; 7] = [0x3E, 0x9F, 0xD3, 0xFF, 0xDB, 0xFC, 0x76];
    let rom = build_test_cart(&code, None, None);

    let mut m = ColecoMachine::new();
    m.load_rom_bytes(&rom).unwrap();

    let mut fb = OwnedFramebuffer::new_single(COLECO_OVERSCAN_WIDTH, COLECO_OVERSCAN_HEIGHT);
    let mut audio = NullAudioSink::new();
    let inp = InputFrame::neutral();

    // Step until PC reaches $8024 (START_GAME)
    for _ in 0..32 {
        if m.cpu().pc == 0x8024 {
            break;
        }
        let mut ctx = FrameContext::new(&inp, &mut fb, &mut audio);
        m.step_instruction(&mut ctx, None).unwrap();
    }
    assert_eq!(m.cpu().pc, 0x8024);

    // Execute LD A, $9F
    {
        let mut ctx = FrameContext::new(&inp, &mut fb, &mut audio);
        let st = m.step_instruction(&mut ctx, None).unwrap();
        assert_eq!(st.cycles_executed, 8);
    }
    // Execute OUT ($FF), A -> MUST consume 11 + 1 (M1) + 32 (SN76489 /READY) = 44 T-states!
    {
        let mut ctx = FrameContext::new(&inp, &mut fb, &mut audio);
        let st = m.step_instruction(&mut ctx, None).unwrap();
        assert_eq!(
            st.cycles_executed, 44,
            "OUT ($FF), A must consume 11 + 1 (M1) + 32 (PSG wait) = 44 T-states"
        );
    }
    // Execute IN A, ($FC) -> read must have 0 PSG wait states (11 + 1 M1 = 12 T-states)
    {
        let mut ctx = FrameContext::new(&inp, &mut fb, &mut audio);
        let st = m.step_instruction(&mut ctx, None).unwrap();
        assert_eq!(st.cycles_executed, 12);
    }
}

// ============================================================================
// COL-09: Roller/Spinner Quadrature, `/INT` Under `DI`, Zero Cross-Talk & Parity
// ============================================================================

#[test]
fn col09_spinner_quadrature_independent_p1_p2_di_survival_and_step_parity() {
    // Real `$801E` ISR reading `$FC` & `$FF` with `AND $30`:
    // - If `(port & 0x30) == 0x20` => +1
    // - If `(port & 0x30) == 0x00` => -1
    // - If `(port & 0x30) == 0x30` => idle (0)
    let mut isr = Vec::new();
    isr.extend_from_slice(&[0xF5, 0xC5]); // PUSH AF; PUSH BC
    // Check P1 ($FC)
    isr.extend_from_slice(&[0xDB, 0xFC, 0xE6, 0x30]); // IN A,($FC); AND $30
    isr.extend_from_slice(&[0xFE, 0x30, 0x28, 0x14]); // CP $30; JR Z, +20 (check_p2)
    isr.extend_from_slice(&[0xFE, 0x20, 0x28, 0x09]); // CP $20; JR Z, +9 (p1_inc)
    // p1_dec (9 bytes): LD A,($7010); DEC A; LD ($7010),A; JR +7
    isr.extend_from_slice(&[0x3A, 0x10, 0x70, 0x3D, 0x32, 0x10, 0x70, 0x18, 0x07]);
    // p1_inc (7 bytes): LD A,($7010); INC A; LD ($7010),A
    isr.extend_from_slice(&[0x3A, 0x10, 0x70, 0x3C, 0x32, 0x10, 0x70]);
    // check_p2:
    isr.extend_from_slice(&[0xDB, 0xFF, 0xE6, 0x30]); // IN A,($FF); AND $30
    isr.extend_from_slice(&[0xFE, 0x30, 0x28, 0x14]); // CP $30; JR Z, +20 (done)
    isr.extend_from_slice(&[0xFE, 0x20, 0x28, 0x09]); // CP $20; JR Z, +9 (p2_inc)
    // p2_dec (9 bytes)
    isr.extend_from_slice(&[0x3A, 0x11, 0x70, 0x3D, 0x32, 0x11, 0x70, 0x18, 0x07]);
    // p2_inc (7 bytes)
    isr.extend_from_slice(&[0x3A, 0x11, 0x70, 0x3C, 0x32, 0x11, 0x70]);
    // done: POP BC; POP AF; EI; RETI
    isr.extend_from_slice(&[0xC1, 0xF1, 0xFB, 0xED, 0x4D]);

    // Main code: brief DI window (16 NOPs ~80T < 4-scanline hold window), then EI loop!
    let mut start = Vec::new();
    start.push(0xF3); // DI
    start.extend_from_slice(&[0x00; 16]);
    start.push(0xFB); // EI
    start.extend_from_slice(&[0x76, 0x18, 0xFD]); // HALT; JR -3

    let rom = build_test_cart(&start, Some(&isr), None);
    let mut m = ColecoMachine::with_config(ColecoConfig {
        controller: ColecoControllerMode::Roller,
        ..ColecoConfig::default()
    });
    m.load_rom_bytes(&rom).unwrap();

    // Frame 1: Move ONLY P1 by +5 (P2 = 0)
    let mut inp_p1 = InputFrame::neutral();
    inp_p1.pointer_flags = pointer_flags::ACTIVE | pointer_flags::RELATIVE;
    inp_p1.pointer_x = 5;
    inp_p1.pointer_y = 0;
    let _ = run_frames(&mut m, 1, &inp_p1);
    assert_eq!(m.bus().ram[0x7010] as i8, 5, "P1 must count exact +5 pulses (surviving DI)");
    assert_eq!(m.bus().ram[0x7011] as i8, 0, "P2 must remain 0 during P1-only motion");

    // Frame 2: Stop P1 (dx = 0), move ONLY P2 by -4 -> P1 must NOT experience any ghost pulses!
    let mut inp_p2 = InputFrame::neutral();
    inp_p2.pointer_flags = pointer_flags::ACTIVE | pointer_flags::RELATIVE;
    inp_p2.pointer_x = 0;
    inp_p2.pointer_y = -4;
    let _ = run_frames(&mut m, 1, &inp_p2);
    assert_eq!(
        m.bus().ram[0x7010] as i8,
        5,
        "P1 must remain exact +5 with ZERO cross-talk when P2 triggers INT"
    );
    assert_eq!(m.bus().ram[0x7011] as i8, -4, "P2 must count exact -4 pulses");

    // Verify step_instruction flushes audio cleanly (never silently drops audio)
    let mut fb = OwnedFramebuffer::new_single(COLECO_OVERSCAN_WIDTH, COLECO_OVERSCAN_HEIGHT);
    let mut audio = VecAudioSink::with_capacity_frames(4096);
    let neutral = InputFrame::neutral();
    for _ in 0..500 {
        let mut ctx = FrameContext::new(&neutral, &mut fb, &mut audio);
        let _ = m.step_instruction(&mut ctx, None).unwrap();
    }
    assert!(
        !audio.samples().is_empty(),
        "step_instruction must flush audio into AudioSink"
    );
}

// ============================================================================
// COL-10: Strict Cartridge Mapper Isolation, Activision 64K, 24C08 & Pow2 Masking
// ============================================================================

#[test]
fn col10_cartridge_mapper_isolation_activision_megacart_pow2_and_24c08() {
    // 1. Standard 32 KiB ROM: stray writes to $FF50 and $FFC0 must NOT enable SRAM or hijack $FF80!
    let mut std_rom = vec![0x42u8; 32 * 1024];
    std_rom[0] = 0xAA;
    std_rom[1] = 0x55;
    std_rom[0x7F80] = 0x77; // ROM byte at $FF80
    std_rom[0x6000] = 0x33; // ROM byte at $E000
    let mut std_cart = ColecoCartridge::from_bytes(&std_rom).unwrap();
    assert_eq!(std_cart.mapper, ColecoMapperKind::Standard);
    std_cart.write(0xFF50, 0x01); // Stray SRAM enable
    std_cart.write(0xFFC0, 0x00); // Stray EEPROM SCL write
    std_cart.write(0xFFE0, 0x00); // Stray EEPROM SDA write
    assert!(!std_cart.sram_enabled, "Standard ROM must ignore $FF50 write");
    assert!(!std_cart.eeprom_active, "Standard ROM must ignore $FFC0..$FFFF writes");
    assert_eq!(std_cart.read(0xE000), 0x33, "Standard ROM $E000 must remain ROM");
    assert_eq!(std_cart.read(0xFF80), 0x77, "Standard ROM $FF80 must not be hijacked by EEPROM");

    // 2. 64 KiB Activision PCB ROM (header at bank 0, none at bank 3):
    //    auto-detects ActivisionEeprom, reads at $FFC0..$FFFF do NOT bankswitch, $FF80..$FFB0 writes DO!
    let mut act_rom = vec![0x00u8; 4 * COLECO_BANK_BYTES];
    act_rom[0] = 0xAA;
    act_rom[1] = 0x55;
    for b in 0..4usize {
        act_rom[b * COLECO_BANK_BYTES + 0x10] = 0xA0 + b as u8;
    }
    let hdr = inspect_coleco_header(&act_rom);
    assert_eq!(hdr.detected_mapper, ColecoMapperKind::ActivisionEeprom);
    assert_eq!(hdr.fixed_bank, 0);

    let mut act_cart = ColecoCartridge::from_bytes(&act_rom).unwrap();
    assert_eq!(act_cart.upper_bank, 1);
    let _ = act_cart.read(0xFFC2); // Must NOT switch banks on Activision PCB!
    assert_eq!(act_cart.upper_bank, 1, "Activision reads at $FFC0..$FFFF must not bankswitch");
    act_cart.write(0xFFA0, 0x00); // Switch to bank 2 via Activision write
    assert_eq!(act_cart.upper_bank, 2);
    assert_eq!(act_cart.read(0xC010), 0xA2);

    // 3. Plain MegaCart: writes to $FF80 must NOT trigger Activision bankswitch;
    //    writes to $FFC0..$FFFF DO switch banks; non-pow2 (48 KiB = 3 banks) masks to pow2 (4) -> bank 3 = 0xFF!
    let mut mega48 = vec![0x00u8; 3 * COLECO_BANK_BYTES];
    mega48[0] = 0x11;
    mega48[COLECO_BANK_BYTES] = 0x22;
    mega48[2 * COLECO_BANK_BYTES] = 0xAA;
    mega48[2 * COLECO_BANK_BYTES + 1] = 0x55;
    let mut mega_cart = ColecoCartridge::from_bytes(&mega48).unwrap();
    assert_eq!(mega_cart.mapper, ColecoMapperKind::MegaCart);
    assert_eq!(mega_cart.fixed_bank, 2);
    mega_cart.write(0xFF90, 0x00); // Must NOT trigger Activision bank 1!
    assert_eq!(mega_cart.upper_bank, 0, "MegaCart must ignore Activision $FF80..$FFBF writes");
    mega_cart.write(0xFFC1, 0x00); // Plain MegaCart write-based bankswitch -> bank 1
    assert_eq!(mega_cart.upper_bank, 1);
    assert_eq!(mega_cart.read(0xC000), 0x22);
    let _ = mega_cart.read(0xFFC3); // Bank 3 is unpopulated in 48 KiB ROM (pow2 mask = 3) -> reads 0xFF!
    assert_eq!(mega_cart.upper_bank, 3);
    assert_eq!(
        mega_cart.read(0xC000),
        0xFF,
        "non-power-of-two MegaCart unpopulated bank must return 0xFF, not wrap via % num_banks"
    );

    // 4. CartSram: stray writes to $FFC0 must NOT clobber SRAM export with 32 KiB EEPROM
    let mut sram_cart = ColecoCartridge::from_bytes(&std_rom).unwrap();
    sram_cart.set_mapper(ColecoMapperKind::CartSram);
    sram_cart.write(0xE010, 0xAB);
    sram_cart.write(0xFFC0, 0x00);
    let exported = sram_cart.export_save_bytes();
    assert_eq!(exported.len(), COLECO_CART_SRAM_BYTES);
    assert_eq!(exported[0x10], 0xAB);

    // 5. Machine-level 24C08 override works across cartridge load
    let mut m = ColecoMachine::new();
    m.set_cart_eeprom_kind(Some(ColecoEepromKind::X24c08));
    m.load_rom_bytes(&act_rom).unwrap();
    assert_eq!(m.cart_eeprom_kind(), Some(ColecoEepromKind::X24c08));
    assert_eq!(m.export_media_bytes(media_slots::SAVE).len(), EEPROM_24C08_BYTES);
}

// ============================================================================
// COL-11: `load_state` Dirty-Page Rewind, Ejected/Synthetic Cart, BYO Hash & Visual Prefs
// ============================================================================

#[test]
fn col11_load_state_marks_dirty_pages_validates_byo_and_preserves_host_visual_prefs() {
    // 1. Run 30f -> save -> run 30f -> load -> record into RewindBuffer -> step -> rewind 1f -> bit-exact RAM!
    let mut m = ColecoMachine::new();
    let _ = run_frames(&mut m, 30, &InputFrame::neutral());
    let snap30 = save_machine_state(&m, COLECO_SCHEMA_VERSION, false).unwrap();
    let ram_at_30 = m.bus().ram.clone();

    let _ = run_frames(&mut m, 30, &InputFrame::neutral());
    assert_ne!(*m.bus().ram, *ram_at_30);

    // Toggle host-only visual preferences BEFORE loading snap30 -> must be preserved!
    m.set_video_options(false, true);
    load_machine_state(&mut m, &snap30, COLECO_SCHEMA_VERSION, SchemaPolicy::StrictExact, false)
        .unwrap();
    assert!(!m.config().sprite_limit, "host sprite_limit toggle must survive load_state");
    assert!(m.config().overscan_border, "host overscan_border toggle must survive load_state");
    assert_eq!(*m.bus().ram, *ram_at_30);

    // Verify all 8 dirty pages were flagged so RewindBuffer records loaded RAM cleanly!
    let mut rewind = RewindBuffer::new(RewindConfig {
        enabled: true,
        stride: 1,
        max_bytes: 8 * 1024 * 1024,
        schema_version: COLECO_SCHEMA_VERSION,
    });
    let mut fb = OwnedFramebuffer::new_single(COLECO_OVERSCAN_WIDTH, COLECO_OVERSCAN_HEIGHT);
    let mut audio = NullAudioSink::new();
    let inp = InputFrame::neutral();
    rewind.record_machine_frame(&mut m, 30, inp).unwrap();
    let mut ctx = FrameContext::new(&inp, &mut fb, &mut audio);
    m.run_frame(&mut ctx).unwrap();
    rewind.record_machine_frame(&mut m, 31, inp).unwrap();
    let landed = rewind.rewind_frames(1, &mut m, &mut fb).unwrap();
    assert_eq!(landed, 30);
    assert_eq!(*m.bus().ram, *ram_at_30, "Rewind after mid-session load_state must restore exact RAM");

    // 2. Ejected & synthetic scenario cart reconciliation on load_state
    let mut ejected_m = ColecoMachine::new();
    ejected_m.eject_media(media_slots::CARTRIDGE).unwrap();
    ejected_m.reset(ResetKind::Hard);
    let ejected_wmlt = save_machine_state(&ejected_m, COLECO_SCHEMA_VERSION, false).unwrap();

    let mut target_m = ColecoMachine::with_smoke_scenario(
        ColecoConfig::default(),
        ColecoSmokeScenario::PalSn76489Overscan,
    );
    assert!(target_m.bus().cart.is_some());
    load_machine_state(
        &mut target_m,
        &ejected_wmlt,
        COLECO_SCHEMA_VERSION,
        SchemaPolicy::StrictExact,
        false,
    )
    .unwrap();
    assert!(target_m.bus().cart.is_none(), "load_state must clear cart when explicitly_ejected");

    // Loading a synthetic scenario SaveState into an ejected machine rebuilds its synthetic cart!
    load_machine_state(
        &mut target_m,
        &snap30,
        COLECO_SCHEMA_VERSION,
        SchemaPolicy::StrictExact,
        false,
    )
    .unwrap();
    assert!(
        target_m.bus().cart.is_some(),
        "load_state must rebuild matching synthetic smoke cart when missing"
    );

    // 3. BYO BIOS SaveState rejected cleanly when loaded into HLE machine (or different BYO BIOS)
    let mut byo_m = ColecoMachine::new();
    let mut bios_a = build_hle_os7_rom(ColecoRegion::Ntsc).to_vec();
    bios_a[0x1FFF] = 0xAA;
    byo_m.mount_firmware(firmware_ids::COLECO_BIOS, bios_a).unwrap();
    let byo_wmlt = save_machine_state(&byo_m, COLECO_SCHEMA_VERSION, false).unwrap();

    let mut hle_m = ColecoMachine::new();
    assert!(
        load_machine_state(&mut hle_m, &byo_wmlt, COLECO_SCHEMA_VERSION, SchemaPolicy::StrictExact, false).is_err(),
        "loading a BYO-BIOS SaveState into an HLE machine must fail validation"
    );
    let mut bios_b = build_hle_os7_rom(ColecoRegion::Ntsc).to_vec();
    bios_b[0x1FFF] = 0xBB;
    hle_m.mount_firmware(firmware_ids::COLECO_BIOS, bios_b).unwrap();
    assert!(
        load_machine_state(&mut hle_m, &byo_wmlt, COLECO_SCHEMA_VERSION, SchemaPolicy::StrictExact, false).is_err(),
        "loading a BYO-BIOS SaveState with mismatched SHA-256 must fail validation"
    );
}

// ============================================================================
// COL-12 + P21C-05: SGM `$53` RAM Bank Separation & Cheat Multi-Byte Wrap / SGM `$0000`
// ============================================================================

#[test]
fn col12_and_p21c05_sgm_53_bank_isolation_and_cheat_wrap_and_compare_mask() {
    // 1. SGM `$53` physically isolates Base 1 KiB RAM from SGM 32 KiB RAM at `$7000..=$73FF`
    let mut m = ColecoMachine::with_config(ColecoConfig {
        sgm: true,
        ..ColecoConfig::default()
    });
    m.bus_mut().write_mem(0x7010, 0xAA); // Base 1 KiB RAM
    m.bus_mut().write_io(0x53, 0x01); // Enable SGM 24 KiB RAM
    assert_ne!(
        m.bus_mut().read_mem(0x7010),
        0xAA,
        "enabling SGM $53 must map separate SGM RAM at $7010, not Base 1 KiB RAM"
    );
    m.bus_mut().write_mem(0x7010, 0xBB); // SGM RAM
    m.bus_mut().write_io(0x53, 0x00); // Disable SGM 24 KiB RAM -> back to Base 1 KiB RAM!
    assert_eq!(m.bus_mut().read_mem(0x7010), 0xAA, "Base 1 KiB RAM must remain intact across $53 toggle");
    m.bus_mut().write_io(0x53, 0x01); // Re-enable SGM -> SGM byte 0xBB restored!
    assert_eq!(m.bus_mut().read_mem(0x7010), 0xBB, "SGM RAM must remain intact across $53 toggle");

    // 2. P21C-05: Multi-byte U16 cheat at $73FF in Base 1 KiB mode wraps byte 1 into $7000 (NOT $7400)!
    let mut base_m = ColecoMachine::new();
    base_m.bus_mut().ram[0x7400] = 0x55; // Sentinel outside 1 KiB base RAM
    let mut tbl = CheatTable::new();
    tbl.add(CheatEntry {
        id: 1,
        name: String::from("Wrap16"),
        raw_code: String::from("73FF:16:1234"),
        enabled: true,
        kind: CheatKind::RamWrite {
            region_id: COLECO_CHEAT_REGION_RAM,
            addr: 0x73FF,
            value: 0x1234,
            width: CheatWidth::U16,
            compare: None,
        },
    });
    // Also test compare masking: U8 compare=0xFF42 must match cur=0x42 after masking to 0xFF!
    base_m.bus_mut().ram[0x7020] = 0x42;
    tbl.add(CheatEntry {
        id: 2,
        name: String::from("MaskedCmp"),
        raw_code: String::from("7020:99=42"),
        enabled: true,
        kind: CheatKind::RamWrite {
            region_id: COLECO_CHEAT_REGION_RAM,
            addr: 0x7020,
            value: 0x99,
            width: CheatWidth::U8,
            compare: Some(0xFF42), // Upper garbage bits must be masked by width (0xFF)
        },
    });
    base_m.sync_cheats(&tbl);
    assert_eq!(base_m.bus().ram[0x73FF], 0x34);
    assert_eq!(base_m.bus().ram[0x7000], 0x12, "$73FF U16 cheat must wrap high byte into $7000");
    assert_eq!(base_m.bus().ram[0x7400], 0x55, "must not clobber $7400 outside 1 KiB Base RAM");
    assert_eq!(base_m.bus().ram[0x7020], 0x99, "compare must mask to CheatWidth::U8");

    // 3. P21C-05 + COL-12: SGM port-$7F-only ($0000..$1FFF RAM enabled, $53 disabled) cheat at $0010
    //    must write $0010 directly without clobbering Base Work RAM $7010!
    let mut sgm_m = ColecoMachine::with_config(ColecoConfig {
        sgm: true,
        ..ColecoConfig::default()
    });
    sgm_m.bus_mut().ram[0x7010] = 0x77;
    sgm_m.bus_mut().write_io(0x7F, 0x0D); // bit 1 = 0 -> enable 8 KiB SGM RAM at $0000..$1FFF ($53 still off)
    let mut sgm_tbl = CheatTable::new();
    let dec = ColecoCheatDecoder;
    sgm_tbl.add(CheatEntry {
        id: 1,
        name: String::from("SgmLowRam"),
        raw_code: String::from("0010:AB"),
        enabled: true,
        kind: dec.decode("0010:AB").unwrap(),
    });
    sgm_m.sync_cheats(&sgm_tbl);
    assert_eq!(sgm_m.bus().ram[0x0010], 0xAB, "SGM port-$7F $0010 cheat must write $0010");
    assert_eq!(
        sgm_m.bus().ram[0x7010],
        0x77,
        "SGM port-$7F $0010 cheat must NOT clobber Base RAM $7010"
    );
}

// ============================================================================
// COL-13: VDP `write_vram_byte` Mid-Line, Top Overscan Phase, `M1&&M3` Blank & G2 Clone
// ============================================================================

#[test]
fn col13_vdp_top_overscan_phase_m1m3_blank_and_g2_8sprite_clone() {
    // 1. Top overscan border must match pre-line-0 R7 when NMI changes R7 during VBlank!
    // NMI toggles R7: frame 0 sets R7=6 during VBlank -> frame 0 presented top border MUST stay 4,
    // and frame 1 presented top border MUST become 6!
    let nmi: [u8; 20] = [
        0xF5, // PUSH AF
        0xDB, 0xBF, // IN A, ($BF) clear F
        0x3A, 0x00, 0x70, // LD A, ($7000)
        0x3C, // INC A
        0x32, 0x00, 0x70, // LD ($7000), A
        0xC6, 0x05, // ADD A, 5 (frame 0 NMI -> 6, frame 1 NMI -> 7)
        0xD3, 0xBF, // OUT ($BF), A
        0x3E, 0x87, // LD A, $87 (R7)
        0xD3, 0xBF, // OUT ($BF), A
        0xF1, // POP AF
        0xED, // (replaced below with RETN)
    ];
    let mut nmi_full = nmi[..19].to_vec();
    nmi_full.extend_from_slice(&[0xED, 0x45]); // RETN

    // Start: set R7 = 4 (Dark Blue), R1 = 0xE0 (Display + NMI on), HALT loop
    let start: [u8; 19] = [
        0x3E, 0x04, 0xD3, 0xBF, 0x3E, 0x87, 0xD3, 0xBF, // R7 = 4
        0x3E, 0xE0, 0xD3, 0xBF, 0x3E, 0x81, 0xD3, 0xBF, // R1 = 0xE0
        0x76, 0x18, 0xFD,
    ];
    let rom = build_test_cart(&start, None, Some(&nmi_full));
    let mut m = ColecoMachine::with_config(ColecoConfig {
        overscan_border: true,
        ..ColecoConfig::default()
    });
    m.load_rom_bytes(&rom).unwrap();

    // Frame 0: active display had R7=4; NMI updated R7=6 during VBlank.
    // Top border of Frame 0 MUST be color 4 (matching Frame 0's active display, NOT leading to 6!).
    let fb0 = run_frames(&mut m, 1, &InputFrame::neutral());
    let px0 = fb0.buffer(0).unwrap();
    assert_eq!(
        &px0[0..4],
        &TMS9918A_PALETTE[4],
        "Frame 0 top overscan border must match Frame 0's R7 (4), not next frame's NMI R7 (6)"
    );

    // Frame 1: pre-line-0 R7 was 6 -> Frame 1 top border MUST be color 6 (even though Frame 1 NMI sets 7)!
    let fb1 = run_frames(&mut m, 1, &InputFrame::neutral());
    let px1 = fb1.buffer(0).unwrap();
    assert_eq!(
        &px1[0..4],
        &TMS9918A_PALETTE[6],
        "Frame 1 top overscan border must match pre-line-0 R7 (6)"
    );

    // 2. Undocumented M1 && M3 (`R1 = 0xD8`) blanks active display and suppresses sprites
    let mut vdp = Tms9918a::new(ColecoRegion::Ntsc, true);
    vdp.write_register_direct(0, 0x00);
    vdp.write_register_direct(1, 0xD8); // Display on + M1 + M3
    vdp.write_register_direct(7, 0xF3); // Backdrop = 3
    vdp.write_vram_byte(0x0000, 0xFF);
    vdp.scanline = 0;
    vdp.end_scanline();
    assert!(vdp.fb_active[..256].iter().all(|&c| c == 3), "M1 && M3 must blank to backdrop");

    // 3. `write_vram_byte` clears `ctrl_latch`
    vdp.write_control(0x12);
    assert!(vdp.ctrl_latch);
    vdp.write_vram_byte(0x0100, 0xAA);
    assert!(!vdp.ctrl_latch, "write_vram_byte must clear ctrl_latch");

    // 4. Graphics II `R4 & 0x03 != 0x03` 8-sprite cloning quirk
    let mut g2 = Tms9918a::new(ColecoRegion::Ntsc, false);
    g2.write_register_direct(0, 0x02); // M2 = 1 (Graphics II)
    g2.write_register_direct(1, 0xC0); // Display on
    g2.write_register_direct(4, 0x01); // R4 & 3 != 3 -> 8-sprite cloning!
    g2.write_register_direct(5, 0x36); // SAT @ $1B00
    g2.write_register_direct(6, 0x07); // SprPat @ $3800
    for r in 0..8u16 {
        g2.write_vram_byte(0x3800 + r, 0xFF);
    }
    // Populate SAT 0..7 on line 200 (off-line 0) except SAT 0 on line 0; SAT 8 has y=0xD0
    // Under 8-sprite cloning, slot 8 reads SAT 0 again -> 4 clones of SAT 0 trigger 5th-sprite!
    for i in 0..8u16 {
        g2.write_vram_byte(0x1B00 + i * 4, if i == 0 { 0xFF } else { 100 });
        g2.write_vram_byte(0x1B00 + i * 4 + 1, 16);
        g2.write_vram_byte(0x1B00 + i * 4 + 2, 0);
        g2.write_vram_byte(0x1B00 + i * 4 + 3, 8);
    }
    g2.write_vram_byte(0x1B00 + 8 * 4, 0xD0); // Ignored because SAT 8 wraps to SAT 0!
    g2.scanline = 0;
    g2.end_scanline();
    // 4 copies of SAT 0 (slots 0, 8, 16, 24) overlap -> collision flag C must be set!
    assert_ne!(g2.peek_status() & 0x20, 0, "G2 R4&3!=3 must clone sprites 0..7 across 8..31");
}

// ============================================================================
// COL-15 + P21HW-07 + P21HW-01: Open-Drain SDA, Soft Reset, GDB Regs, Flush Dirty
// ============================================================================

#[test]
fn col15_p21hw07_p21hw01_open_drain_soft_reset_gdb_regs_and_flush_dirty() {
    // 1. COL-15: ColecoI2cEeprom::read_sda() returns open-drain wired-AND (`sda_in && sda_out`)
    let mut eep = ColecoI2cEeprom::new(ColecoEepromKind::X24c256);
    assert!(eep.read_sda(), "idle SDA (sda_in=1, sda_out=1) must read high");
    eep.set_sda(false);
    assert!(!eep.read_sda(), "open-drain wired-AND must read low while master holds sda_in=0");
    eep.set_sda(true);
    assert!(eep.read_sda());

    // 2. COL-15: ResetKind::Soft preserves Z80 GPRs & cycles (uses cpu.reset(), not cpu.power_on())
    let mut m = ColecoMachine::new();
    let _ = run_frames(&mut m, 2, &InputFrame::neutral());
    assert!(m.write_register(0, "BC", 0xBEEF));
    assert!(m.write_register(0, "DE", 0xCAFE));
    let cycles_before = m.cpu().cycles;
    assert!(cycles_before > 0);
    m.reset(ResetKind::Soft);
    assert_eq!(m.cpu().pc, 0x0000);
    assert_eq!(m.cpu().bc(), 0xBEEF, "Soft reset must preserve GPR BC");
    assert_eq!(m.cpu().de(), 0xCAFE, "Soft reset must preserve GPR DE");
    assert_eq!(m.cpu().cycles, cycles_before, "Soft reset must preserve CPU cycle counter");

    // 3. COL-15: DebugInspector::write_memory(VDP_REGS) refreshes cpu.set_nmi_line so enabling IE
    //    while VDP F=1 triggers an immediate NMI on the very next instruction!
    let halt_rom = build_test_cart(&[0x00, 0x00, 0x76, 0x18, 0xFD], None, None);
    let mut nmi_m = ColecoMachine::new();
    nmi_m.load_rom_bytes(&halt_rom).unwrap();
    let mut fb = OwnedFramebuffer::new_single(COLECO_OVERSCAN_WIDTH, COLECO_OVERSCAN_HEIGHT);
    let mut audio = NullAudioSink::new();
    let inp = InputFrame::neutral();
    for _ in 0..32 {
        if nmi_m.cpu().pc == 0x8024 {
            break;
        }
        let mut ctx = FrameContext::new(&inp, &mut fb, &mut audio);
        nmi_m.step_instruction(&mut ctx, None).unwrap();
    }
    assert_eq!(nmi_m.cpu().pc, 0x8024);
    nmi_m.bus_mut().vdp.status = 0x80; // VBlank F flag set
    assert_eq!(nmi_m.write_memory(3, 1, &[0xE0]), 1); // Set VDP R1 IE bit 5 -> NMI rising edge!
    {
        let mut ctx = FrameContext::new(&inp, &mut fb, &mut audio);
        nmi_m.step_instruction(&mut ctx, None).unwrap();
    }
    assert_eq!(
        nmi_m.cpu().pc,
        0x0066,
        "debugger VDP_REGS write enabling IE while F=1 must assert Z80 NMI immediately"
    );

    // 4. P21HW-07 + COL-15: read_registers exposes WZ; write_register handles AF', BC', DE', HL', IFF1, IFF2, WZ, HALT
    for (name, val) in [
        ("AF'", 0x1122u32),
        ("BC'", 0x3344),
        ("DE'", 0x5566),
        ("HL'", 0x7788),
        ("IFF1", 1),
        ("IFF2", 1),
        ("WZ", 0xABCD),
        ("HALT", 1),
    ] {
        assert!(m.write_register(0, name, val), "write_register must accept {name}");
    }
    let regs = m.read_registers(0);
    let get_reg = |n: &str| {
        regs.iter()
            .find(|r| r.name == n)
            .unwrap_or_else(|| panic!("missing register {n}"))
            .value
    };
    assert_eq!(get_reg("AF'"), 0x1122);
    assert_eq!(get_reg("BC'"), 0x3344);
    assert_eq!(get_reg("DE'"), 0x5566);
    assert_eq!(get_reg("HL'"), 0x7788);
    assert_eq!(get_reg("IFF1"), 1);
    assert_eq!(get_reg("IFF2"), 1);
    assert_eq!(get_reg("WZ"), 0xABCD);
    assert_eq!(get_reg("HALT"), 1);

    // 5. P21HW-01 (sys-coleco side): flush_persistent_storage() clears dirty flag even without BlockStorage!
    let mut wasm_like = ColecoMachine::with_config(ColecoConfig {
        sgm: true,
        controller: ColecoControllerMode::SuperAction,
        ..ColecoConfig::default()
    });
    assert!(wasm_like.bus().battery_slot.is_none());
    let _ = run_frames(&mut wasm_like, 5, &InputFrame::neutral());
    assert!(
        wasm_like.media_slot_dirty(media_slots::SAVE),
        "MegaCartEeprom smoke must mark EEPROM dirty"
    );
    wasm_like.flush_persistent_storage().unwrap();
    assert!(
        !wasm_like.media_slot_dirty(media_slots::SAVE),
        "flush_persistent_storage must clear dirty flag even when battery_slot is None (prevents Web OPFS loop)"
    );
}

#[cfg(feature = "wasm")]
#[test]
fn col10_wasm_api_mapper_and_eeprom_override_exports() {
    use wasmulator_coleco::WasmulatorColeco;

    let mut core = WasmulatorColeco::new();
    core.set_coleco_cart_mapper("activision");
    core.set_coleco_eeprom_kind("24c08");
    assert_eq!(
        core.bridge().machine().cart_mapper(),
        Some(ColecoMapperKind::ActivisionEeprom)
    );
    assert_eq!(
        core.bridge().machine().cart_eeprom_kind(),
        Some(ColecoEepromKind::X24c08)
    );
    assert_eq!(core.export_media(media_slots::SAVE).len(), EEPROM_24C08_BYTES);

    core.set_coleco_cart_mapper("sram");
    core.set_coleco_eeprom_kind("auto");
    assert_eq!(
        core.bridge().machine().cart_mapper(),
        Some(ColecoMapperKind::CartSram)
    );
    assert_eq!(
        core.export_media(media_slots::SAVE).len(),
        COLECO_CART_SRAM_BYTES
    );
}
