// SPDX-License-Identifier: MIT
//! Comprehensive end-to-end integration tests for the complete clean-room NDS dual-CPU
//! system engine (`NdsMachine`, `DebugInspector`, and `WasmulatorNds`).
//!
//! Programmatically assembles clean-room MIT `.nds` homebrew ROMs with real ARM946E-S and
//! ARM7TDMI machine code (zero proprietary ROMs, BIOS dumps, or Blowfish keytables).

use std::time::Instant;

use wasmulator_core_api::{
    button_bits, mic_flags, pointer_flags, BlockStorage, BreakpointKind, CoreError, DebugInspector,
    DebugProbe, FrameContext, GpuCommandBuffer, GpuCommandOpcode, InputFrame, Machine,
    MemoryBlockStorage, NullAudioSink, OwnedFramebuffer, ResetKind, ShaderPipelineId, StorageError,
    SystemId, VecAudioSink,
};
use wasmulator_nds::{
    crc16_nds, firmware_ids, layer_mask, media_slots, NdsMachine, WasmulatorNds, BIOS7_BYTES,
    BIOS9_BYTES, MAIN_RAM_BYTES, NDS_HEADER_BYTES, NDS_SCHEMA_VERSION, NDS_SCREEN_HEIGHT,
    NDS_SCREEN_WIDTH, SHADER_NDS_3D_UNIFORM_SLOT0_BYTES, SHADER_NDS_3D_UNIFORM_SLOT1_BYTES,
    SHADER_NDS_3D_VERTEX_STRIDE,
};
use wasmulator_runtime_common::{
    decode_wmlt, load_machine_state, save_machine_state, CheatEngine, RewindBuffer, RewindConfig,
    SchemaPolicy,
};

// ---- Clean-Room Minimal ARMv4T/ARMv5TE Machine-Code Emitter ----

struct ArmAsm {
    base: u32,
    words: Vec<u32>,
    lit_patches: Vec<(usize, u32)>,
}

impl ArmAsm {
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

    /// `MOV Rd, #imm8` (unrotated 8-bit immediate).
    fn mov_imm(&mut self, rd: u32, imm8: u8) {
        self.emit(0xE3A0_0000 | (rd << 12) | u32::from(imm8));
    }

    /// `LDR Rd, =val` via end-of-block literal pool.
    fn ldr_lit(&mut self, rd: u32, val: u32) {
        let idx = self.words.len();
        self.lit_patches.push((idx, val));
        // Placeholder `LDR Rd, [PC, #offset]` patched in `finish()`.
        self.emit(0xE59F_0000 | (rd << 12));
    }

    fn add_imm(&mut self, rd: u32, rn: u32, imm8: u8) {
        self.emit(0xE280_0000 | (rn << 16) | (rd << 12) | u32::from(imm8));
    }

    fn eor_reg(&mut self, rd: u32, rn: u32, rm: u32) {
        self.emit(0xE020_0000 | (rn << 16) | (rd << 12) | rm);
    }

    fn orr_reg(&mut self, rd: u32, rn: u32, rm: u32) {
        self.emit(0xE180_0000 | (rn << 16) | (rd << 12) | rm);
    }

    fn and_imm(&mut self, rd: u32, rn: u32, imm8: u8) {
        self.emit(0xE200_0000 | (rn << 16) | (rd << 12) | u32::from(imm8));
    }

    fn lsl_imm(&mut self, rd: u32, rm: u32, amt: u32) {
        self.emit(0xE1A0_0000 | (rd << 12) | ((amt & 31) << 7) | rm);
    }

    fn lsr_imm(&mut self, rd: u32, rm: u32, amt: u32) {
        self.emit(0xE1A0_0020 | (rd << 12) | ((amt & 31) << 7) | rm);
    }

    fn tst_imm(&mut self, rn: u32, imm8: u8, rot4: u32) {
        self.emit(0xE310_0000 | (rn << 16) | ((rot4 & 0xF) << 8) | u32::from(imm8));
    }

    /// `STR Rd, [Rn, #off12]`
    fn str32(&mut self, rd: u32, rn: u32, off12: u16) {
        self.emit(0xE580_0000 | (rn << 16) | (rd << 12) | u32::from(off12 & 0xFFF));
    }

    /// `LDR Rd, [Rn, #off12]`
    fn ldr32(&mut self, rd: u32, rn: u32, off12: u16) {
        self.emit(0xE590_0000 | (rn << 16) | (rd << 12) | u32::from(off12 & 0xFFF));
    }

    /// `STRB Rd, [Rn, #off12]`
    fn str8(&mut self, rd: u32, rn: u32, off12: u16) {
        self.emit(0xE5C0_0000 | (rn << 16) | (rd << 12) | u32::from(off12 & 0xFFF));
    }

    /// `LDRB Rd, [Rn, #off12]`
    fn ldr8(&mut self, rd: u32, rn: u32, off12: u16) {
        self.emit(0xE5D0_0000 | (rn << 16) | (rd << 12) | u32::from(off12 & 0xFFF));
    }

    /// `STRH Rd, [Rn, #off8]`
    fn str16(&mut self, rd: u32, rn: u32, off8: u8) {
        let hi = u32::from(off8 >> 4);
        let lo = u32::from(off8 & 0xF);
        self.emit(0xE1C0_00B0 | (rn << 16) | (rd << 12) | (hi << 8) | lo);
    }

    /// `LDRH Rd, [Rn, #off8]`
    fn ldr16(&mut self, rd: u32, rn: u32, off8: u8) {
        let hi = u32::from(off8 >> 4);
        let lo = u32::from(off8 & 0xF);
        self.emit(0xE1D0_00B0 | (rn << 16) | (rd << 12) | (hi << 8) | lo);
    }

    /// `SWI #(num << 16)` (standard NDS ARM SWI encoding).
    fn swi(&mut self, num: u8) {
        self.emit(0xEF00_0000 | (u32::from(num) << 16));
    }

    /// Branch `B<cond>` to absolute target address `target`.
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

    fn bx(&mut self, rm: u32) {
        self.emit(0xE12F_FF10 | (rm & 0xF));
    }

    /// Finalizes literal pool and returns assembled little-endian machine-code bytes.
    fn finish(mut self) -> Vec<u8> {
        let patches = core::mem::take(&mut self.lit_patches);
        for (ins_idx, val) in patches {
            let lit_idx = self.words.len();
            self.words.push(val);
            let ins_pc = self.base + (ins_idx as u32) * 4 + 8;
            let lit_addr = self.base + (lit_idx as u32) * 4;
            let off = lit_addr - ins_pc;
            assert!(off < 4096, "literal pool offset overflow: {off}");
            self.words[ins_idx] |= off;
        }
        let mut bytes = Vec::with_capacity(self.words.len() * 4);
        for w in self.words {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        bytes
    }
}

/// Builds a valid clean-room `.nds` homebrew ROM image with ARM9 + ARM7 binaries and CRC-16.
fn build_nds_rom(
    title: &str,
    arm9_addr: u32,
    arm9_code: &[u8],
    arm7_addr: u32,
    arm7_code: &[u8],
) -> Vec<u8> {
    let arm9_off: usize = 0x8000;
    let arm7_off: usize = ((arm9_off + arm9_code.len() + 0x1FF) & !0x1FF).max(0xA000);
    let total_len = ((arm7_off + arm7_code.len() + 0x1FF) & !0x1FF).max(0x10000);
    let mut rom = vec![0u8; total_len];

    let tb = title.as_bytes();
    let tlen = tb.len().min(12);
    rom[0..tlen].copy_from_slice(&tb[..tlen]);
    rom[0x00C..0x010].copy_from_slice(b"WMLT");
    rom[0x010..0x012].copy_from_slice(b"00");
    rom[0x014] = 1; // 256 KiB nominal chip

    // ARM9 header fields
    rom[0x020..0x024].copy_from_slice(&(arm9_off as u32).to_le_bytes());
    rom[0x024..0x028].copy_from_slice(&arm9_addr.to_le_bytes());
    rom[0x028..0x02C].copy_from_slice(&arm9_addr.to_le_bytes());
    rom[0x02C..0x030].copy_from_slice(&(arm9_code.len() as u32).to_le_bytes());

    // ARM7 header fields
    rom[0x030..0x034].copy_from_slice(&(arm7_off as u32).to_le_bytes());
    rom[0x034..0x038].copy_from_slice(&arm7_addr.to_le_bytes());
    rom[0x038..0x03C].copy_from_slice(&arm7_addr.to_le_bytes());
    rom[0x03C..0x040].copy_from_slice(&(arm7_code.len() as u32).to_le_bytes());

    rom[0x080..0x084].copy_from_slice(&(total_len as u32).to_le_bytes());
    rom[0x084..0x088].copy_from_slice(&(NDS_HEADER_BYTES as u32).to_le_bytes());

    let crc = crc16_nds(0xFFFF, &rom[0..0x15E]);
    rom[0x15E..0x160].copy_from_slice(&crc.to_le_bytes());

    rom[arm9_off..arm9_off + arm9_code.len()].copy_from_slice(arm9_code);
    rom[arm7_off..arm7_off + arm7_code.len()].copy_from_slice(arm7_code);
    rom
}

fn read_main_u32(machine: &NdsMachine, addr: u32) -> u32 {
    let off = (addr as usize) & (MAIN_RAM_BYTES - 1);
    let ram = &machine.bus().main_ram;
    u32::from_le_bytes([ram[off], ram[off + 1], ram[off + 2], ram[off + 3]])
}

// ---- Test 1: Dual-CPU Boot, IPC, DMA, Timers, Math, HLE SWIs, Wi-Fi ----

#[test]
fn dual_cpu_boot_ipc_dma_timers_math_hle_swi_and_wifi() {
    let arm9_base = 0x0200_0000;
    let arm7_base = 0x0238_0000;

    // ---- ARM9 Program ----
    let mut a9 = ArmAsm::new(arm9_base);
    // 1. Install ARM9 VBlank IRQ handler at DTCM top - 4 (`0x027C_3FFC`), enable VBlank IRQ
    let irq9_addr = arm9_base + 0x200; // We'll jump over the handler or put it at fixed offset
                                       // Actually let's place main code linearly and branch over the IRQ handler!
    a9.ldr_lit(0, 0x0400_0000); // R0 = IO base
                                // Enable IPC FIFO (bit 15 | bit 3 clear)
    a9.ldr_lit(1, 0x8008);
    a9.str16(1, 0, 0x84); // wait: 0x184 > 255 for str16, so load R4 = 0x0400_0180!
    a9.words.pop();
    a9.ldr_lit(4, 0x0400_0180);
    a9.str16(1, 4, 0x04); // IPCFIFOCNT = 0x8008
                          // Send IPCSYNC nibble 0x5 + IRQ (bit 13)
    a9.ldr_lit(1, (1 << 13) | (5 << 8));
    a9.str16(1, 4, 0x00); // IPCSYNC
                          // Send 0x1122_3344 via IPCFIFOSEND ($0400_0188)
    a9.ldr_lit(1, 0x1122_3344);
    a9.str32(1, 4, 0x08);

    // Wait for ARM7 reply in IPCFIFOCNT bit 8 == 0 (recv not empty)
    let wait_ipc = a9.pc();
    a9.ldr16(2, 4, 0x04);
    a9.tst_imm(2, 1, 12); // bit 8: 1 ROR 24 = 0x100
    a9.bne(wait_ipc);

    // Read IPCFIFORECV ($0410_0000) -> store at 0x0210_0000
    a9.ldr_lit(5, 0x0410_0000);
    a9.ldr32(1, 5, 0);
    a9.ldr_lit(6, 0x0210_0000);
    a9.str32(1, 6, 0x00); // [0x0210_0000] = IPC reply (0x4488_66EE)

    // 2. ARM9 Hardware Divider (1000 / 7 -> quot=142, rem=6) & Sqrt (144 -> 12)
    a9.ldr_lit(7, 0x0400_0280);
    a9.mov_imm(1, 0);
    a9.str16(1, 7, 0x00); // DIVCNT = 0 (32/32)
    a9.ldr_lit(1, 1000);
    a9.str32(1, 7, 0x10); // DIV_NUMER_L
    a9.mov_imm(1, 7);
    a9.str32(1, 7, 0x18); // DIV_DENOM_L
    a9.ldr32(2, 7, 0x20); // DIV_RESULT_L -> 142
    a9.ldr32(3, 7, 0x28); // DIVREM_RESULT_L -> 6
    a9.str32(2, 6, 0x04);
    a9.str32(3, 6, 0x08);

    a9.mov_imm(1, 0);
    a9.str16(1, 7, 0x30); // SQRTCNT = 0 (32-bit)
    a9.mov_imm(1, 144);
    a9.str32(1, 7, 0x38); // SQRT_PARAM_L
    a9.ldr32(2, 7, 0x34); // SQRT_RESULT -> 12
    a9.str32(2, 6, 0x0C);

    // 3. Immediate 32-bit ARM9 DMA0: copy 4 words from 0x0210_0000 -> 0x0210_0100
    a9.ldr_lit(8, 0x0400_00B0);
    a9.ldr_lit(1, 0x0210_0000);
    a9.str32(1, 8, 0x00); // DMA0SAD
    a9.ldr_lit(1, 0x0210_0100);
    a9.str32(1, 8, 0x04); // DMA0DAD
    a9.ldr_lit(1, (1 << 31) | (1 << 26) | 4); // Enable | 32-bit | 4 words
    a9.str32(1, 8, 0x08); // DMA0CNT

    // 4. ARM9 Timer 0 overflow check (reload 0xFFF0, /1, IRQ enable)
    a9.ldr_lit(8, 0x0400_0100);
    a9.ldr_lit(1, 0x00C0_FFF0); // reload=0xFFF0, cnt=0x00C0 (Start+IRQ+/1)
    a9.str32(1, 8, 0x00);

    // 5. HLE SWI tests: SWI 0x09 Div(-75, 8) -> r0=-9, r1=-3, r3=9; SWI 0x0D Sqrt(625) -> 25
    a9.ldr_lit(0, (-75i32) as u32);
    a9.mov_imm(1, 8);
    a9.swi(0x09);
    a9.str32(0, 6, 0x10); // -9
    a9.str32(1, 6, 0x14); // -3
    a9.str32(3, 6, 0x18); // 9

    a9.ldr_lit(0, 625);
    a9.swi(0x0D);
    a9.str32(0, 6, 0x1C); // 25

    // HLE SWI 0x0C CpuFastSet fill: fill 8 words at 0x0210_0200 with [0x0210_0000]
    a9.ldr_lit(0, 0x0210_0000);
    a9.ldr_lit(1, 0x0210_0200);
    a9.ldr_lit(2, (1 << 24) | 8); // Fill 8 words
    a9.swi(0x0C);

    // HLE SWI 0x11 LZ77UnCompWram: prepare tiny LZ77 stream at 0x0210_0300 -> decompress to 0x0210_0340
    // 4 raw bytes "WMLT": header = 0x10 | (4 << 8), flags=0x00, data='W','M','L','T'
    a9.ldr_lit(0, 0x0210_0300);
    a9.ldr_lit(1, 0x0000_0410);
    a9.str32(1, 0, 0);
    a9.ldr_lit(1, 0x4C4D_5700); // flags=0, 'W', 'M', 'L'
    a9.str32(1, 0, 4);
    a9.mov_imm(1, b'T');
    a9.str8(1, 0, 8);
    a9.ldr_lit(1, 0x0210_0340);
    a9.swi(0x11);

    // 6. Install ARM9 VBlank IRQ handler & run VBlankIntrWait loop incrementing [0x0210_0040]
    // Enable VBlank IRQ in DISPSTAT ($0400_0004 bit 3), IE ($0400_0210 bit 0), IME ($0400_0208 = 1)
    a9.ldr_lit(9, 0x027C_3FFC);
    a9.ldr_lit(1, irq9_addr);
    a9.str32(1, 9, 0); // [dtcm_top - 4] = irq9_addr
    a9.ldr_lit(8, 0x0400_0000);
    a9.mov_imm(1, 1 << 3);
    a9.str16(1, 8, 0x04); // DISPSTAT = VBlank IRQ enable
    a9.ldr_lit(8, 0x0400_0208);
    a9.mov_imm(1, 1);
    a9.str32(1, 8, 0x08); // IE = bit 0 (VBlank)
    a9.str32(1, 8, 0x00); // IME = 1

    let vbl_loop = a9.pc();
    a9.swi(0x05); // VBlankIntrWait!
    a9.ldr32(1, 6, 0x40);
    a9.add_imm(1, 1, 1);
    a9.str32(1, 6, 0x40);
    a9.b(vbl_loop);

    // Pad up to irq9_addr (`arm9_base + 0x200`) and emit clean-room ARM9 IRQ handler!
    let mut a9_bytes = a9.finish();
    assert!(a9_bytes.len() <= 0x200);
    a9_bytes.resize(0x200, 0);

    let mut irq9 = ArmAsm::new(irq9_addr);
    // Acknowledge IF9 (`$0400_0214`) and OR into BIOS INTR_CHECK (`0x027C_3FF8`)
    irq9.ldr_lit(0, 0x0400_0214);
    irq9.ldr32(1, 0, 0); // R1 = IF
    irq9.str32(1, 0, 0); // Clear IF
    irq9.ldr_lit(2, 0x027C_3FF8);
    irq9.ldr32(3, 2, 0);
    irq9.orr_reg(3, 3, 1);
    irq9.str32(3, 2, 0); // INTR_CHECK |= IF
    irq9.bx(14); // Return to HLE BIOS9 IRQ stub
    a9_bytes.extend_from_slice(&irq9.finish());

    // ---- ARM7 Program ----
    let mut a7 = ArmAsm::new(arm7_base);
    a7.ldr_lit(4, 0x0400_0180);
    a7.ldr_lit(1, 0x8008);
    a7.str16(1, 4, 0x04); // IPCFIFOCNT enable

    // Wait for ARM9 IPC FIFO word
    let wait7 = a7.pc();
    a7.ldr16(2, 4, 0x04);
    a7.tst_imm(2, 1, 12); // bit 8 (recv empty)
    a7.bne(wait7);

    // Read IPCFIFORECV ($0410_0000), XOR 0x55AA_55AA, send back via IPCFIFOSEND
    a7.ldr_lit(5, 0x0410_0000);
    a7.ldr32(1, 5, 0);
    a7.ldr_lit(2, 0x55AA_55AA);
    a7.eor_reg(1, 1, 2);
    a7.str32(1, 4, 0x08); // IPCFIFOSEND

    // Read IPCSYNC nibble from ARM9 -> store at 0x0210_0028
    a7.ldr16(1, 4, 0x00);
    a7.and_imm(1, 1, 0x0F);
    a7.ldr_lit(6, 0x0210_0020);
    a7.str32(1, 6, 0x08);

    // Probe Local Loopback Wi-Fi hardware ID ($0480_0000 -> 0x1440) & BB chip ID ($0480_0158/15C -> 0x6D)
    a7.ldr_lit(7, 0x0480_0000);
    a7.ldr16(1, 7, 0x00); // W_ID = 0x1440
    a7.str32(1, 6, 0x00); // [0x0210_0020] = 0x1440
    a7.ldr_lit(7, 0x0480_0158);
    a7.ldr_lit(1, 0x6000); // Read BB reg 0x00
    a7.str16(1, 7, 0x00);
    a7.ldr16(2, 7, 0x04); // W_BB_READ ($0480_015C) = 0x6D
    a7.str32(2, 6, 0x04); // [0x0210_0024] = 0x6D

    // Halt ARM7 cleanly in idle loop (`SWI 0x06 Halt`)
    let halt7 = a7.pc();
    a7.swi(0x06);
    a7.b(halt7);
    let a7_bytes = a7.finish();

    let rom = build_nds_rom("DUALCPU_TEST", arm9_base, &a9_bytes, arm7_base, &a7_bytes);

    let mut machine = NdsMachine::new();
    machine.load_rom_bytes(rom).unwrap();

    let mut fb = OwnedFramebuffer::new_dual(
        (NDS_SCREEN_WIDTH, NDS_SCREEN_HEIGHT),
        (NDS_SCREEN_WIDTH, NDS_SCREEN_HEIGHT),
    );
    let mut audio = NullAudioSink::default();
    let input = InputFrame::neutral();

    for _ in 0..5 {
        fb.begin_frame();
        let mut ctx = FrameContext::new(&input, &mut fb, &mut audio);
        machine.run_frame(&mut ctx).unwrap();
    }

    // Verify IPC FIFO reply (`0x1122_3344 ^ 0x55AA_55AA = 0x4488_66EE`) & IPCSYNC nibble (`5`)
    assert_eq!(read_main_u32(&machine, 0x0210_0000), 0x4488_66EE);
    assert_eq!(read_main_u32(&machine, 0x0210_0028), 5);
    // Verify ARM9 Hardware Div/Sqrt
    assert_eq!(read_main_u32(&machine, 0x0210_0004), 142);
    assert_eq!(read_main_u32(&machine, 0x0210_0008), 6);
    assert_eq!(read_main_u32(&machine, 0x0210_000C), 12);
    // Verify ARM9 Immediate DMA0 copy (4 words)
    assert_eq!(read_main_u32(&machine, 0x0210_0100), 0x4488_66EE);
    assert_eq!(read_main_u32(&machine, 0x0210_0104), 142);
    assert_eq!(read_main_u32(&machine, 0x0210_0108), 6);
    assert_eq!(read_main_u32(&machine, 0x0210_010C), 12);
    // Verify ARM9 Timer 0 overflow set Timer0 IRQ flag bit 3 (captured into DTCM INTR_CHECK or IF9)
    assert_ne!(
        (machine.bus().if9 | machine.bus().read_intr_check(false)) & (1 << 3),
        0
    );
    // Verify HLE SWI Div, Sqrt, CpuFastSet, LZ77UnCompWram
    assert_eq!(read_main_u32(&machine, 0x0210_0010) as i32, -9);
    assert_eq!(read_main_u32(&machine, 0x0210_0014) as i32, -3);
    assert_eq!(read_main_u32(&machine, 0x0210_0018), 9);
    assert_eq!(read_main_u32(&machine, 0x0210_001C), 25);
    assert_eq!(read_main_u32(&machine, 0x0210_0200), 0x4488_66EE);
    assert_eq!(read_main_u32(&machine, 0x0210_021C), 0x4488_66EE);
    assert_eq!(&machine.bus().main_ram[0x0010_0340..0x0010_0344], b"WMLT");
    // Verify Local Loopback Wi-Fi init probes
    assert_eq!(read_main_u32(&machine, 0x0210_0020), 0x1440);
    assert_eq!(read_main_u32(&machine, 0x0210_0024), 0x6D);
    // Verify VBlankIntrWait loop executed on every VBlank (5 frames!)
    assert_eq!(read_main_u32(&machine, 0x0210_0040), 5);
}

// ---- Test 2: Dual 2D + GX 3D FIFO (`WGP1` `SHADER_NDS_3D`) + `DISPCAPCNT` + Software 3D ----

#[test]
fn dual_screen_2d_gx3d_wgp1_virtual_rtt_and_software_composite() {
    let arm9_base = 0x0200_0000;
    let arm7_base = 0x0238_0000;

    let mut a9 = ArmAsm::new(arm9_base);
    // Map VRAM Bank D -> LCDC (0x80) for DISPCAPCNT target (`rtt_id = 3`)
    a9.ldr_lit(0, 0x0400_0240);
    a9.mov_imm(1, 0x80);
    a9.str8(1, 0, 3); // VRAMCNT_D = LCDC

    // Palette RAM: Engine A backdrop = blue (0x7C00), Engine B backdrop = green (0x03E0)
    a9.ldr_lit(0, 0x0500_0000);
    a9.ldr_lit(1, 0x7C00);
    a9.str16(1, 0, 0);
    a9.ldr_lit(0, 0x0500_0400);
    a9.ldr_lit(1, 0x03E0);
    a9.str16(1, 0, 0);

    // Engine A DISPCNT = Display Mode 1 | BG0 | BG0_3D (`0x0001_0108`), Engine B = Mode 1 (`0x0001_0000`)
    a9.ldr_lit(0, 0x0400_0000);
    a9.ldr_lit(1, 0x0001_0108);
    a9.str32(1, 0, 0);
    a9.ldr_lit(0, 0x0400_1000);
    a9.ldr_lit(1, 0x0001_0000);
    a9.str32(1, 0, 0);

    // Enable DISPCAPCNT: active (bit 31) | 256x192 (3<<20) | bank D (3<<16) | source A graphics
    a9.ldr_lit(0, 0x0400_0064);
    a9.ldr_lit(1, (1 << 31) | (3 << 20) | (3 << 16));
    a9.str32(1, 0, 0);

    // Configure GX 3D: clear color transparent black (alpha=0), viewport 0,0..255,191
    a9.ldr_lit(0, 0x0400_0060);
    a9.mov_imm(1, 0x09); // DISP3DCNT: textures + alpha blend
    a9.str16(1, 0, 0);
    a9.ldr_lit(0, 0x0400_0350);
    a9.mov_imm(1, 0);
    a9.str32(1, 0, 0); // CLEAR_COLOR (alpha=0 -> 2D backdrop visible around triangle!)
    a9.ldr_lit(1, 0x7FFF);
    a9.str16(1, 0, 4); // CLEAR_DEPTH

    // Direct GX command ports (`$0400_0400 + (cmd << 2)`):
    a9.ldr_lit(4, 0x0400_0400);
    a9.mov_imm(1, 0);
    a9.str32(1, 4, 0x10 << 2); // MTX_MODE = Projection
    a9.str32(1, 4, 0x15 << 2); // MTX_IDENTITY
    a9.mov_imm(1, 2);
    a9.str32(1, 4, 0x10 << 2); // MTX_MODE = Pos+Vec
    a9.str32(1, 4, 0x15 << 2); // MTX_IDENTITY
    a9.ldr_lit(1, (191 << 24) | (255 << 16));
    a9.str32(1, 4, 0x60 << 2); // VIEWPORT 0,0..255,191
    a9.ldr_lit(1, (31 << 16) | (3 << 6)); // POLYGON_ATTR: alpha=31, front+back
    a9.str32(1, 4, 0x29 << 2);
    a9.mov_imm(1, 0);
    a9.str32(1, 4, 0x2A << 2); // TEXIMAGE_PARAM = untextured

    // Emit centered red triangle covering (128, 96)
    a9.mov_imm(1, 0);
    a9.str32(1, 4, 0x40 << 2); // BEGIN_VTXS (Triangles)
    a9.mov_imm(1, 0x1F); // COLOR = pure red
    a9.str32(1, 4, 0x20 << 2);
    // V0 = (-0.5, -0.5, 0)
    a9.ldr_lit(
        1,
        ((-2048i16 as u16) as u32) | (((-2048i16 as u16) as u32) << 16),
    );
    a9.str32(1, 4, 0x23 << 2);
    a9.mov_imm(2, 0);
    a9.str32(2, 4, 0x23 << 2);
    // V1 = (+0.5, -0.5, 0)
    a9.ldr_lit(
        1,
        ((2048i16 as u16) as u32) | (((-2048i16 as u16) as u32) << 16),
    );
    a9.str32(1, 4, 0x23 << 2);
    a9.str32(2, 4, 0x23 << 2);
    // V2 = (0.0, +0.5, 0)
    a9.ldr_lit(1, ((2048i16 as u16) as u32) << 16);
    a9.str32(1, 4, 0x23 << 2);
    a9.str32(2, 4, 0x23 << 2);
    a9.str32(2, 4, 0x41 << 2); // END_VTXS

    // SWAP_BUFFERS with W-buffering (bit 1)
    a9.mov_imm(1, 2);
    a9.str32(1, 4, 0x50 << 2);

    let done9 = a9.pc();
    a9.swi(0x06); // Halt
    a9.b(done9);
    let a9_bytes = a9.finish();

    let mut a7 = ArmAsm::new(arm7_base);
    let done7 = a7.pc();
    a7.swi(0x06);
    a7.b(done7);
    let a7_bytes = a7.finish();

    let rom = build_nds_rom("GFX3D_TEST", arm9_base, &a9_bytes, arm7_base, &a7_bytes);

    // 1. Hardware 3D WGP1 path at 2× internal scale
    let mut machine = NdsMachine::new();
    machine.set_internal_3d_scale(2);
    machine.load_rom_bytes(rom.clone()).unwrap();

    let mut fb = OwnedFramebuffer::new_dual(
        (NDS_SCREEN_WIDTH, NDS_SCREEN_HEIGHT),
        (NDS_SCREEN_WIDTH, NDS_SCREEN_HEIGHT),
    );
    let mut audio = NullAudioSink::new();
    let mut gpu_cmds = GpuCommandBuffer::with_capacity(8192);
    let input = InputFrame::neutral();

    // Frame 0 sets up 2D/3D/`DISPCAPCNT` and commits SWAP_BUFFERS at VBlank;
    // Frame 1 latches `DISPCAPCNT` at scanline 0, captures all 192 lines, and emits `CaptureVirtualRtt`!
    let mut stats = Default::default();
    for _ in 0..2 {
        fb.begin_frame();
        gpu_cmds.clear();
        let mut ctx =
            FrameContext::new(&input, &mut fb, &mut audio).with_gpu_commands(&mut gpu_cmds);
        stats = machine.run_frame(&mut ctx).unwrap();
    }
    assert!(stats.gpu_command_bytes > 0);

    // Verify Display 1 (Bottom Screen = Engine B) is green!
    let bot = fb.presented_pixels(1).unwrap();
    assert!(bot[0] == 0 && bot[1] > 240 && bot[2] == 0);

    // Verify exact locked WGP1 SHADER_NDS_3D command contract!
    let ops: Vec<GpuCommandOpcode> = gpu_cmds.iter().map(|c| c.opcode).collect();
    assert_eq!(
        ops,
        vec![
            GpuCommandOpcode::BeginPass,
            GpuCommandOpcode::BindPipeline,
            GpuCommandOpcode::SetViewport,
            GpuCommandOpcode::SetScissor,
            GpuCommandOpcode::SetUniforms,
            GpuCommandOpcode::SetUniforms,
            GpuCommandOpcode::UploadVertices,
            GpuCommandOpcode::UploadIndices,
            GpuCommandOpcode::DrawIndexed,
            GpuCommandOpcode::EndPass,
            GpuCommandOpcode::CaptureVirtualRtt,
        ]
    );
    for cmd in gpu_cmds.iter() {
        match cmd.opcode {
            GpuCommandOpcode::BindPipeline => {
                let pid = u16::from_le_bytes([cmd.payload[0], cmd.payload[1]]);
                assert_eq!(
                    ShaderPipelineId::from_u16(pid),
                    Some(ShaderPipelineId::Nds3d)
                );
            }
            GpuCommandOpcode::SetViewport => {
                let f = |i: usize| {
                    f32::from_bits(u32::from_le_bytes(
                        cmd.payload[i..i + 4].try_into().unwrap(),
                    ))
                };
                // Must stay native 1× (256×192) even at 2× scale!
                assert_eq!((f(0), f(4), f(8), f(12)), (0.0, 0.0, 256.0, 192.0));
            }
            GpuCommandOpcode::SetUniforms => {
                let slot = u32::from_le_bytes(cmd.payload[0..4].try_into().unwrap());
                let len = u32::from_le_bytes(cmd.payload[4..8].try_into().unwrap()) as usize;
                if slot == 0 {
                    assert_eq!(len, SHADER_NDS_3D_UNIFORM_SLOT0_BYTES);
                    let scale = u32::from_le_bytes(cmd.payload[20..24].try_into().unwrap());
                    assert_eq!(scale, 2);
                } else if slot == 1 {
                    assert_eq!(len, SHADER_NDS_3D_UNIFORM_SLOT1_BYTES);
                }
            }
            GpuCommandOpcode::UploadVertices => {
                let stride = u16::from_le_bytes([cmd.payload[0], cmd.payload[1]]);
                let count = u32::from_le_bytes(cmd.payload[4..8].try_into().unwrap());
                assert_eq!(stride, SHADER_NDS_3D_VERTEX_STRIDE);
                assert_eq!(count, 3);
                // attr[1] = clip_f[3] * 256.0 == 256.0
                let w_depth =
                    f32::from_bits(u32::from_le_bytes(cmd.payload[52..56].try_into().unwrap()));
                assert!((w_depth - 256.0).abs() < 1e-4);
            }
            GpuCommandOpcode::CaptureVirtualRtt => {
                let rtt_id = u32::from_le_bytes(cmd.payload[0..4].try_into().unwrap());
                assert_eq!(rtt_id, 3);
            }
            _ => {}
        }
    }

    // Test async host GPU readback injection into VRAM Bank D (rtt_id = 3)
    let mut readback = vec![0u8; (NDS_SCREEN_WIDTH as usize) * (NDS_SCREEN_HEIGHT as usize) * 4];
    readback[0..4].copy_from_slice(&[0x00, 0xFF, 0x00, 0xFF]); // bright green at (0,0)
    machine.set_readback_framebuffer(3, &readback);
    let bank_d = machine.bus().vram.bank_slice(3);
    assert_eq!(u16::from_le_bytes([bank_d[0], bank_d[1]]), 0x83E0);

    // 2. Headless Software 3D Composite path (`gpu_commands: None`)
    let mut sw_machine = NdsMachine::new();
    sw_machine.load_rom_bytes(rom).unwrap();
    // Frame 0 submits geometry & swaps at VBlank; Frame 1 composites software 3D into Engine A BG0!
    for _ in 0..2 {
        fb.begin_frame();
        let mut ctx = FrameContext::new(&input, &mut fb, &mut audio);
        sw_machine.run_frame(&mut ctx).unwrap();
    }
    let top = fb.presented_pixels(0).unwrap();
    // Corner (0, 0) outside triangle -> blue 2D backdrop
    assert!(top[0] == 0 && top[1] == 0 && top[2] > 240);
    // Center (128, 96) inside triangle -> red software-3D pixel composited into Engine A BG0!
    let center_off = (96 * 256 + 128) * 4;
    assert!(
        top[center_off] > 240 && top[center_off + 1] == 0 && top[center_off + 2] == 0,
        "expected red 3D triangle at center, got {:?}",
        &top[center_off..center_off + 4]
    );
}

// ---- Test 3: 16-ch ARM7 Audio -> 48 kHz SIMD Sinc DRC ----

#[test]
fn arm7_16ch_audio_resamples_to_48khz_sinc_drc() {
    let arm9_base = 0x0200_0000;
    let arm7_base = 0x0238_0000;

    let mut a9 = ArmAsm::new(arm9_base);
    let h9 = a9.pc();
    a9.swi(0x06);
    a9.b(h9);

    let mut a7 = ArmAsm::new(arm7_base);
    // Write 4-sample PCM16 wave at 0x0210_0000: [+16000, +16000, -16000, -16000]
    a7.ldr_lit(0, 0x0210_0000);
    a7.ldr_lit(1, 0x3E80_3E80);
    a7.str32(1, 0, 0);
    a7.ldr_lit(1, 0xC180_C180);
    a7.str32(1, 0, 4);

    // Enable master SOUNDCNT ($0400_0500 = 0x807F)
    a7.ldr_lit(4, 0x0400_0400);
    a7.ldr_lit(1, 0x807F);
    a7.str32(1, 4, 0x100);
    // Channel 0: PCM16 loop at 0x0210_0000, timer 0xFC00, pan center (64), vol 127
    a7.str32(0, 4, 0x04); // SOUND0SAD
    a7.ldr_lit(1, 0x0000_FC00); // tmr=0xFC00, pnt=0
    a7.str32(1, 4, 0x08);
    a7.mov_imm(1, 2); // len = 2 words (8 bytes = 4 samples)
    a7.str32(1, 4, 0x0C);
    a7.ldr_lit(1, (1 << 31) | (1 << 29) | (1 << 27) | (64 << 16) | 127);
    a7.str32(1, 4, 0x00); // SOUND0CNT start!

    let h7 = a7.pc();
    a7.swi(0x06);
    a7.b(h7);

    let rom = build_nds_rom(
        "AUDIO_TEST",
        arm9_base,
        &a9.finish(),
        arm7_base,
        &a7.finish(),
    );
    let mut machine = NdsMachine::new();
    machine.load_rom_bytes(rom).unwrap();

    let mut fb = OwnedFramebuffer::new_dual((256, 192), (256, 192));
    let mut audio = VecAudioSink::with_capacity_frames(4096);
    let input = InputFrame::neutral();

    let mut total_frames = 0u32;
    for _ in 0..3 {
        let mut ctx = FrameContext::new(&input, &mut fb, &mut audio).with_present_video(false);
        let stats = machine.run_frame(&mut ctx).unwrap();
        total_frames += stats.audio_frames_produced;
    }

    // 3 frames @ 59.8261 Hz -> ~2407 stereo frames @ 48 kHz
    assert!(
        (total_frames as i32 - 2407).abs() <= 15,
        "unexpected 48kHz audio frames: {total_frames}"
    );
    let samples = audio.samples();
    assert_eq!(samples.len(), total_frames as usize * 2);
    let peak = samples.iter().fold(0.0f32, |m, &s| {
        assert!(s.is_finite() && (-1.0..=1.0).contains(&s));
        m.max(s.abs())
    });
    assert!(peak > 0.15, "expected audible PCM16 output, peak={peak}");
}

// ---- Test 4: Touch Screen SPI ADC, Mic (Live + Synthetic Blow), Lid Close, ARDS Cheats ----

#[test]
fn touch_mic_lid_and_ards_cheats() {
    let arm9_base = 0x0200_0000;
    let arm7_base = 0x0238_0000;

    let mut a9 = ArmAsm::new(arm9_base);
    let h9 = a9.pc();
    a9.swi(0x06);
    a9.b(h9);

    // ARM7 installs a real clean-room IRQ handler at `0x0380_FFFC` that latches IRQ flags into
    // `[0x0210_0214]`, clears `IF7`, and sets BIOS `INTR_CHECK` (`0x0380_FFF8`), then loops every
    // VBlank sampling KEYINPUT, EXTKEYIN, Touch X/Y, and Mic ADC via SPI!
    let irq7_addr = arm7_base + 0x200;
    let mut a7 = ArmAsm::new(arm7_base);
    a7.ldr_lit(0, 0x0380_FFFC);
    a7.ldr_lit(1, irq7_addr);
    a7.str32(1, 0, 0); // Install ARM7 IRQ handler
    a7.ldr_lit(0, 0x0400_0004);
    a7.mov_imm(1, 1 << 3);
    a7.str16(1, 0, 0); // DISPSTAT7 VBlank IRQ enable
    a7.ldr_lit(0, 0x0400_0208);
    a7.ldr_lit(1, (1 << 0) | (1 << 22)); // IE7 = VBlank | HINGE
    a7.str32(1, 0, 8);
    a7.mov_imm(1, 1);
    a7.str32(1, 0, 0); // IME7 = 1

    let frame_loop = a7.pc();
    a7.ldr_lit(6, 0x0210_0200);
    a7.ldr_lit(0, 0x0400_0130);
    a7.ldr16(1, 0, 0); // KEYINPUT
    a7.str32(1, 6, 0x00);
    a7.ldr16(1, 0, 6); // EXTKEYIN
    a7.str32(1, 6, 0x04);

    // Helper sequence: SPI Device 2 (Touch/Mic) transfer
    a7.ldr_lit(5, 0x0400_01C0);
    // Read Touch X (cmd 0xD0)
    a7.ldr_lit(1, (1 << 15) | (1 << 11) | (2 << 8)); // Hold CS
    a7.str16(1, 5, 0);
    a7.mov_imm(2, 0xD0);
    a7.str8(2, 5, 2);
    a7.mov_imm(2, 0x00);
    a7.str8(2, 5, 2);
    a7.ldr8(3, 5, 2); // hi
    a7.ldr_lit(1, (1 << 15) | (2 << 8)); // Release CS
    a7.str16(1, 5, 0);
    a7.str8(2, 5, 2);
    a7.ldr8(4, 5, 2); // lo
    a7.and_imm(3, 3, 0x7F);
    a7.lsl_imm(3, 3, 5);
    a7.lsr_imm(4, 4, 3);
    a7.orr_reg(3, 3, 4);
    a7.str32(3, 6, 0x08); // [0x0210_0208] = adc_x

    // Read Touch Y (cmd 0x90)
    a7.ldr_lit(1, (1 << 15) | (1 << 11) | (2 << 8));
    a7.str16(1, 5, 0);
    a7.mov_imm(2, 0x90);
    a7.str8(2, 5, 2);
    a7.mov_imm(2, 0x00);
    a7.str8(2, 5, 2);
    a7.ldr8(3, 5, 2);
    a7.ldr_lit(1, (1 << 15) | (2 << 8));
    a7.str16(1, 5, 0);
    a7.str8(2, 5, 2);
    a7.ldr8(4, 5, 2);
    a7.and_imm(3, 3, 0x7F);
    a7.lsl_imm(3, 3, 5);
    a7.lsr_imm(4, 4, 3);
    a7.orr_reg(3, 3, 4);
    a7.str32(3, 6, 0x0C); // [0x0210_020C] = adc_y

    // Read Mic AUX (cmd 0xE4)
    a7.ldr_lit(1, (1 << 15) | (1 << 11) | (2 << 8));
    a7.str16(1, 5, 0);
    a7.mov_imm(2, 0xE4);
    a7.str8(2, 5, 2);
    a7.mov_imm(2, 0x00);
    a7.str8(2, 5, 2);
    a7.ldr8(3, 5, 2);
    a7.ldr_lit(1, (1 << 15) | (2 << 8));
    a7.str16(1, 5, 0);
    a7.str8(2, 5, 2);
    a7.ldr8(4, 5, 2);
    a7.and_imm(3, 3, 0x7F);
    a7.lsl_imm(3, 3, 5);
    a7.lsr_imm(4, 4, 3);
    a7.orr_reg(3, 3, 4);
    a7.str32(3, 6, 0x10); // [0x0210_0210] = mic_adc

    a7.swi(0x05); // Wait next VBlank
    a7.b(frame_loop);

    let mut a7_bytes = a7.finish();
    assert!(a7_bytes.len() <= 0x200);
    a7_bytes.resize(0x200, 0);

    let mut irq7 = ArmAsm::new(irq7_addr);
    irq7.ldr_lit(0, 0x0400_0214);
    irq7.ldr32(1, 0, 0); // R1 = IF7
    irq7.str32(1, 0, 0); // Ack IF7
    irq7.ldr_lit(2, 0x0380_FFF8);
    irq7.ldr32(3, 2, 0);
    irq7.orr_reg(3, 3, 1);
    irq7.str32(3, 2, 0); // INTR_CHECK7 |= IF7
    irq7.ldr_lit(2, 0x0210_0214);
    irq7.ldr32(3, 2, 0);
    irq7.orr_reg(3, 3, 1);
    irq7.str32(3, 2, 0); // Sticky seen-IRQ log in Main RAM
    irq7.bx(14);
    a7_bytes.extend_from_slice(&irq7.finish());

    let rom = build_nds_rom("INPUT_TEST", arm9_base, &a9.finish(), arm7_base, &a7_bytes);
    let mut machine = NdsMachine::new();
    machine.load_rom_bytes(rom).unwrap();

    let mut fb = OwnedFramebuffer::new_dual((256, 192), (256, 192));
    let mut audio = NullAudioSink::new();

    // Frame 1: Pad A|X|Y|LID, Display 1 touch at (160, 112), Live Mic = 180
    let mut inp = InputFrame::neutral();
    inp.pad_buttons[0] = button_bits::A | button_bits::X | button_bits::Y | button_bits::LID;
    inp.pointer_x = 160;
    inp.pointer_y = 112;
    inp.pointer_flags = pointer_flags::ACTIVE | (1 << pointer_flags::DISPLAY_ID_SHIFT);
    inp.mic_level = 180;
    inp.mic_flags = mic_flags::LIVE_MIC;

    {
        let mut ctx = FrameContext::new(&inp, &mut fb, &mut audio).with_present_video(false);
        machine.run_frame(&mut ctx).unwrap();
    }

    let ki = read_main_u32(&machine, 0x0210_0200);
    let ext = read_main_u32(&machine, 0x0210_0204);
    assert_eq!(ki & 1, 0); // A pressed (active low)
    assert_eq!(ext & 0x03, 0); // X & Y pressed (active low)
    assert_eq!(ext & (1 << 6), 0); // Pen down (active low)
    assert_ne!(ext & (1 << 7), 0); // Lid closed (bit 7 = 1)
    assert_eq!(read_main_u32(&machine, 0x0210_0208), 160 << 4);
    assert_eq!(read_main_u32(&machine, 0x0210_020C), 112 << 4);
    assert_eq!(read_main_u32(&machine, 0x0210_0210), 180 << 4);

    // Frame 2: Open Lid (fires HINGE IRQ bit 22 via ARM7 IRQ handler!) + Synthetic Blow Mic
    let mut inp2 = InputFrame::neutral();
    inp2.mic_flags = mic_flags::SYNTHETIC_BLOW;
    inp2.mic_level = 220;
    {
        let mut ctx = FrameContext::new(&inp2, &mut fb, &mut audio).with_present_video(false);
        machine.run_frame(&mut ctx).unwrap();
    }
    assert_ne!(read_main_u32(&machine, 0x0210_0214) & (1 << 22), 0); // Hinge open IRQ serviced!
    let ext2 = read_main_u32(&machine, 0x0210_0204);
    assert_eq!(ext2 & (1 << 7), 0); // Lid open
    assert_ne!(ext2 & (1 << 6), 0); // Pen up
    let blow_sample = read_main_u32(&machine, 0x0210_0210);
    assert_ne!(blow_sample, 0x0800);

    // Multi-line Action Replay DS (ARDS) cheats via CheatEngine + NdsMachine::sync_cheats
    let mut cheats = CheatEngine::new();
    cheats
        .parse_and_add(
            SystemId::Nds,
            "ARDS Bundle",
            "02100300 1337C0DE\n\
             12100304 0000BEEF\n\
             22100306 0000005A\n\
             52100300 1337C0DE\n\
             02100308 CAFEBABE\n\
             D2000000 00000000",
        )
        .unwrap();
    machine.sync_cheats(cheats.table());
    assert_eq!(read_main_u32(&machine, 0x0210_0300), 0x1337_C0DE);
    assert_eq!(read_main_u32(&machine, 0x0210_0304) & 0xFFFF, 0xBEEF);
    assert_eq!((read_main_u32(&machine, 0x0210_0304) >> 16) & 0xFF, 0x5A);
    assert_eq!(read_main_u32(&machine, 0x0210_0308), 0xCAFE_BABE);
}

// ---- Test 5: >128 MiB Chunked BlockStorage Streaming, SPI Save Round-Trip, Encrypted ROM ----

struct Virtual160MiBHomebrew {
    total_len: u64,
    base_rom: Vec<u8>,
}

impl Virtual160MiBHomebrew {
    fn deep_pattern(offset: u64) -> u8 {
        ((offset >> 14) ^ (offset.wrapping_mul(29) >> 3)) as u8
    }
}

impl BlockStorage for Virtual160MiBHomebrew {
    fn len(&self) -> u64 {
        self.total_len
    }

    fn read_at(&mut self, offset: u64, out: &mut [u8]) -> Result<usize, StorageError> {
        if offset > self.total_len {
            return Err(StorageError::OutOfBounds {
                offset,
                len: out.len(),
                capacity: self.total_len,
            });
        }
        let avail = (self.total_len - offset).min(out.len() as u64) as usize;
        for (i, dst) in out[..avail].iter_mut().enumerate() {
            let pos = offset + i as u64;
            *dst = if (pos as usize) < self.base_rom.len() {
                self.base_rom[pos as usize]
            } else {
                Self::deep_pattern(pos)
            };
        }
        Ok(avail)
    }
}

#[test]
fn large_160mib_streaming_spi_save_roundtrip_and_encrypted_secure_area_gate() {
    let arm9_base = 0x0200_0000;
    let arm7_base = 0x0238_0000;

    // ARM9 issues Gamecard 0xB7 read at 130 MiB (`0x0820_0000`) AND writes SPI Flash save byte!
    let mut a9 = ArmAsm::new(arm9_base);
    a9.ldr_lit(4, 0x0400_01A0);
    // Enable Slot 1 (`AUXSPICNT = 0x8000`)
    a9.ldr_lit(1, 0x8000);
    a9.str16(1, 4, 0x00);
    // Command `0xB7 08 20 00 00 00 00 00` -> little-endian lo = `0x0020_08B7`, hi = `0x0000_0000`
    a9.ldr_lit(1, 0x0020_08B7);
    a9.str32(1, 4, 0x08);
    a9.mov_imm(1, 0);
    a9.str32(1, 4, 0x0C);
    // ROMCTRL = Start (bit 31) | 512 bytes (1 << 24)
    a9.ldr_lit(1, (1 << 31) | (1 << 24));
    a9.str32(1, 4, 0x04);
    // Read first 32-bit word from GAMECARD_DATA ($0410_0010) -> store at 0x0210_0400
    a9.ldr_lit(5, 0x0410_0010);
    a9.ldr32(2, 5, 0);
    a9.ldr_lit(6, 0x0210_0400);
    a9.str32(2, 6, 0);

    // Write 0x42 to SPI Save Flash at address 0x000010 using AUXSPICNT/AUXSPIDATA
    // WREN (0x06) with CS release
    a9.ldr_lit(1, (1 << 15) | (1 << 13));
    a9.str16(1, 4, 0x00);
    a9.mov_imm(2, 0x06);
    a9.str8(2, 4, 0x02);
    // Page Write (0x0A) addr 0x000010 -> data 0x42
    a9.ldr_lit(1, (1 << 15) | (1 << 13) | (1 << 6)); // Hold CS
    a9.str16(1, 4, 0x00);
    a9.mov_imm(2, 0x0A);
    a9.str8(2, 4, 0x02);
    a9.mov_imm(2, 0x00);
    a9.str8(2, 4, 0x02);
    a9.str8(2, 4, 0x02);
    a9.mov_imm(2, 0x10);
    a9.str8(2, 4, 0x02);
    a9.ldr_lit(1, (1 << 15) | (1 << 13)); // Release CS on final byte
    a9.str16(1, 4, 0x00);
    a9.mov_imm(2, 0x42);
    a9.str8(2, 4, 0x02);

    let h9 = a9.pc();
    a9.swi(0x06);
    a9.b(h9);

    let mut a7 = ArmAsm::new(arm7_base);
    let h7 = a7.pc();
    a7.swi(0x06);
    a7.b(h7);

    let base_rom = build_nds_rom(
        "BIG160MIB",
        arm9_base,
        &a9.finish(),
        arm7_base,
        &a7.finish(),
    );
    let total_len = 160u64 * 1024 * 1024;
    let storage = Virtual160MiBHomebrew {
        total_len,
        base_rom: base_rom.clone(),
    };

    let mut machine = NdsMachine::new();
    machine
        .mount_media(media_slots::GAME_CARD, Box::new(storage))
        .unwrap();
    // Mount writable Slot 1 save backup backing store
    let save_backing = MemoryBlockStorage::new_writable(vec![0xFFu8; 512 * 1024]);
    machine
        .mount_media(media_slots::SAVE_BACKUP, Box::new(save_backing))
        .unwrap();

    let mut fb = OwnedFramebuffer::new_dual((256, 192), (256, 192));
    let mut audio = NullAudioSink::default();
    let input = InputFrame::neutral();
    let stats = {
        let mut ctx = FrameContext::new(&input, &mut fb, &mut audio).with_present_video(false);
        machine.run_frame(&mut ctx).unwrap()
    };

    // Verify streamed 130 MiB word matches virtual 160 MiB ROM pattern without allocating 160 MiB!
    let target = 0x0820_0000u64;
    let expected = u32::from_le_bytes([
        Virtual160MiBHomebrew::deep_pattern(target),
        Virtual160MiBHomebrew::deep_pattern(target + 1),
        Virtual160MiBHomebrew::deep_pattern(target + 2),
        Virtual160MiBHomebrew::deep_pattern(target + 3),
    ]);
    assert_eq!(read_main_u32(&machine, 0x0210_0400), expected);
    assert!(
        machine
            .bus()
            .cart
            .as_ref()
            .unwrap()
            .cache_stats()
            .resident_blocks
            <= 16,
        "160 MiB ROM should stream only touched 64 KiB blocks!"
    );

    // Verify SPI Save dirty flag, flush, export_media_bytes, and reload into fresh machine!
    assert!(stats.persistent_dirty);
    let exported = machine.export_media_bytes(media_slots::SAVE_BACKUP);
    assert_eq!(exported.len(), 512 * 1024);
    assert_eq!(exported[0x10], 0x42);
    machine.flush_persistent_storage().unwrap();
    assert!(!machine.bus().cart.as_ref().unwrap().spi_backup().is_dirty());

    let mut machine2 = NdsMachine::new();
    machine2.load_rom_bytes(base_rom).unwrap();
    machine2
        .mount_media(
            media_slots::SAVE_BACKUP,
            Box::new(MemoryBlockStorage::new_writable(exported)),
        )
        .unwrap();
    assert_eq!(
        machine2.bus().cart.as_ref().unwrap().spi_backup().data()[0x10],
        0x42
    );

    // Encrypted Secure Area rejection without BYO BIOS (zero Blowfish keytables!)
    let mut enc_rom = vec![0u8; 0x10000];
    enc_rom[0x020..0x024].copy_from_slice(&0x4000u32.to_le_bytes());
    enc_rom[0x06C..0x06E].copy_from_slice(&0x1234u16.to_le_bytes());
    enc_rom[0x4000..0x4008].copy_from_slice(&[0xDE, 0xAD, 0xBE, 0xEF, 0x01, 0x02, 0x03, 0x04]);
    let mut enc_machine = NdsMachine::new();
    assert!(matches!(
        enc_machine.load_rom_bytes(enc_rom.clone()),
        Err(CoreError::EncryptedMediaUnsupported(_))
    ));
    // Providing local BYO BIOS7 + BIOS9 unlocks encrypted Secure Area mount; clear_firmware reverts cleanly.
    enc_machine
        .mount_firmware(firmware_ids::BIOS7, vec![0u8; BIOS7_BYTES])
        .unwrap();
    enc_machine
        .mount_firmware(firmware_ids::BIOS9, vec![0u8; BIOS9_BYTES])
        .unwrap();
    enc_machine.load_rom_bytes(enc_rom).unwrap();
    enc_machine.clear_firmware(firmware_ids::BIOS7).unwrap();
    enc_machine.clear_firmware(firmware_ids::BIOS9).unwrap();
    assert!(enc_machine.bus().bios7.is_none());
    assert!(enc_machine.bus().bios9.is_none());
}

// ---- Test 6: Dual-Determinism WMLT SaveState, Stride-6 Rewind, DebugInspector, WasmulatorNds ----

struct TraceCollector(Vec<u32>);
impl DebugProbe for TraceCollector {
    fn on_cpu_trace(&mut self, record: &wasmulator_core_api::CpuTraceRecord) {
        self.0.push(record.pc);
    }
}

#[test]
fn savestate_dual_determinism_rewind_debug_inspector_and_wasm_bridge() {
    let arm9_base = 0x0200_0000;
    let arm7_base = 0x0238_0000;

    // Stateful dual-CPU program that mutates RAM, submits evolving 3D geometry, and drives audio!
    let mut a9 = ArmAsm::new(arm9_base);
    a9.ldr_lit(0, 0x0400_0000);
    a9.ldr_lit(1, 0x0001_0108); // Mode 0 + BG0_3D
    a9.str32(1, 0, 0);
    a9.mov_imm(1, 1 << 3);
    a9.str16(1, 0, 4); // DISPSTAT VBlank IRQ
    a9.ldr_lit(0, 0x0400_0210);
    a9.mov_imm(1, 1);
    a9.str32(1, 0, 0); // IE9 = VBlank

    let loop9 = a9.pc();
    a9.ldr_lit(6, 0x0210_0000);
    a9.ldr32(1, 6, 0);
    a9.add_imm(1, 1, 1);
    a9.str32(1, 6, 0); // counter++
                       // Submit triangle whose red shade varies with frame counter
    a9.ldr_lit(4, 0x0400_0400);
    a9.mov_imm(2, 0);
    a9.ldr_lit(3, (31 << 16) | (3 << 6));
    a9.str32(3, 4, 0x29 << 2); // POLYGON_ATTR (latched at BEGIN_VTXS)
    a9.str32(2, 4, 0x40 << 2); // BEGIN_VTXS
    a9.and_imm(3, 1, 0x1F);
    a9.str32(3, 4, 0x20 << 2); // COLOR = counter & 31
    a9.ldr_lit(
        3,
        ((-1024i16 as u16) as u32) | (((-1024i16 as u16) as u32) << 16),
    );
    a9.str32(3, 4, 0x23 << 2);
    a9.str32(2, 4, 0x23 << 2);
    a9.ldr_lit(
        3,
        ((1024i16 as u16) as u32) | (((-1024i16 as u16) as u32) << 16),
    );
    a9.str32(3, 4, 0x23 << 2);
    a9.str32(2, 4, 0x23 << 2);
    a9.ldr_lit(3, ((1024i16 as u16) as u32) << 16);
    a9.str32(3, 4, 0x23 << 2);
    a9.str32(2, 4, 0x23 << 2);
    a9.str32(2, 4, 0x41 << 2); // END_VTXS
    a9.str32(2, 4, 0x50 << 2); // SWAP_BUFFERS
    a9.swi(0x05); // VBlankIntrWait
    a9.b(loop9);

    let mut a7 = ArmAsm::new(arm7_base);
    a7.ldr_lit(4, 0x0400_0400);
    a7.ldr_lit(1, 0x807F);
    a7.str32(1, 4, 0x100); // SOUNDCNT enable
                           // PSG ch 8 square wave
    a7.ldr_lit(1, 0x0000_FC00);
    a7.str32(1, 4, 0x88);
    a7.ldr_lit(1, (1 << 31) | (3 << 29) | (3 << 24) | (64 << 16) | 80);
    a7.str32(1, 4, 0x80);
    a7.ldr_lit(0, 0x0400_0004);
    a7.mov_imm(1, 1 << 3);
    a7.str16(1, 0, 0);
    a7.ldr_lit(0, 0x0400_0210);
    a7.mov_imm(1, 1);
    a7.str32(1, 0, 0);
    let loop7 = a7.pc();
    a7.ldr_lit(6, 0x0210_0004);
    a7.ldr32(1, 6, 0);
    a7.add_imm(1, 1, 3);
    a7.str32(1, 6, 0);
    a7.swi(0x05);
    a7.b(loop7);

    let rom = build_nds_rom("DET_TEST", arm9_base, &a9.finish(), arm7_base, &a7.finish());

    // Machine A: continuous 12 frames
    let mut mach_a = NdsMachine::new();
    mach_a.load_rom_bytes(rom.clone()).unwrap();
    let mut fb_a = OwnedFramebuffer::new_dual((256, 192), (256, 192));
    let mut aud_a = VecAudioSink::with_capacity_frames(16384);
    let mut gpu_a = GpuCommandBuffer::with_capacity(8192);
    let input = InputFrame::neutral();

    for f in 0..12 {
        if f == 6 {
            aud_a.clear(); // Capture only frames 6..12 for split-run audio bit-parity!
        }
        fb_a.begin_frame();
        gpu_a.clear();
        let mut ctx =
            FrameContext::new(&input, &mut fb_a, &mut aud_a).with_gpu_commands(&mut gpu_a);
        mach_a.run_frame(&mut ctx).unwrap();
    }

    // Machine B: 6 frames -> save WMLT -> load into Machine C -> 6 frames
    let mut mach_b = NdsMachine::new();
    mach_b.load_rom_bytes(rom.clone()).unwrap();
    let mut fb_b = OwnedFramebuffer::new_dual((256, 192), (256, 192));
    let mut aud_b = NullAudioSink::new();
    let mut gpu_b = GpuCommandBuffer::with_capacity(8192);
    for _ in 0..6 {
        fb_b.begin_frame();
        gpu_b.clear();
        let mut ctx =
            FrameContext::new(&input, &mut fb_b, &mut aud_b).with_gpu_commands(&mut gpu_b);
        mach_b.run_frame(&mut ctx).unwrap();
    }

    let t_save = Instant::now();
    let wmlt_bytes = save_machine_state(&mach_b, NDS_SCHEMA_VERSION, true).unwrap();
    let save_ms = t_save.elapsed().as_secs_f64() * 1000.0;

    // Verify all 12 guest-only sections exist in WMLT container!
    let (_hdr, reader) = decode_wmlt(
        &wmlt_bytes,
        Some(SystemId::Nds),
        Some((NDS_SCHEMA_VERSION, SchemaPolicy::StrictExact)),
        None,
    )
    .unwrap();
    let tags: Vec<&str> = reader.sections().iter().map(|s| s.tag.as_str()).collect();
    assert_eq!(
        tags,
        vec![
            "ARM9",
            "ARM7",
            "MAIN_RAM",
            "TCM_WRAM",
            "VRAM",
            "PPU2D",
            "GX3D",
            "AUDIO",
            "BUS_IPC",
            "CART_SAVE",
            "WIFI",
            "SCHEDULER",
        ]
    );

    let mut mach_c = NdsMachine::new();
    mach_c.load_rom_bytes(rom.clone()).unwrap();
    let t_load = Instant::now();
    load_machine_state(
        &mut mach_c,
        &wmlt_bytes,
        NDS_SCHEMA_VERSION,
        SchemaPolicy::StrictExact,
        true,
    )
    .unwrap();
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
    #[cfg(not(debug_assertions))]
    {
        assert!(
            save_ms <= 50.0,
            "SaveState save took {save_ms:.2} ms (> 50 ms)"
        );
        assert!(
            load_ms <= 50.0,
            "SaveState load took {load_ms:.2} ms (> 50 ms)"
        );
    }
    let _ = (save_ms, load_ms);
    // Block cache must be cleanly cleared on load!
    assert_eq!(mach_c.arm9().executor().hits(), 0);
    assert_eq!(mach_c.arm7().executor().hits(), 0);

    let mut fb_c = OwnedFramebuffer::new_dual((256, 192), (256, 192));
    let mut aud_c = VecAudioSink::with_capacity_frames(16384);
    let mut gpu_c = GpuCommandBuffer::with_capacity(8192);
    for _ in 0..6 {
        fb_c.begin_frame();
        gpu_c.clear();
        let mut ctx =
            FrameContext::new(&input, &mut fb_c, &mut aud_c).with_gpu_commands(&mut gpu_c);
        mach_c.run_frame(&mut ctx).unwrap();
    }

    // Dual-determinism bit-exact assertions: CPU, 4 MiB RAM, 48 kHz Audio, AND WGP1 GpuCommandBuffer!
    assert_eq!(mach_a.arm9().regs(), mach_c.arm9().regs());
    assert_eq!(mach_a.arm9().cpsr(), mach_c.arm9().cpsr());
    assert_eq!(mach_a.arm9().cycles(), mach_c.arm9().cycles());
    assert_eq!(mach_a.arm7().regs(), mach_c.arm7().regs());
    assert_eq!(mach_a.arm7().cpsr(), mach_c.arm7().cpsr());
    assert_eq!(mach_a.arm7().cycles(), mach_c.arm7().cycles());
    assert_eq!(mach_a.bus().main_ram, mach_c.bus().main_ram);
    assert_eq!(gpu_a.as_bytes(), gpu_c.as_bytes());
    let bits_a: Vec<u32> = aud_a.samples().iter().map(|s| s.to_bits()).collect();
    let bits_c: Vec<u32> = aud_c.samples().iter().map(|s| s.to_bits()).collect();
    assert_eq!(bits_a, bits_c);

    // ---- Stride-6 Dirty-Page Rewind ----
    let mut mach_rw = NdsMachine::new();
    mach_rw.load_rom_bytes(rom.clone()).unwrap();
    let mut rewind = RewindBuffer::new(RewindConfig {
        enabled: true,
        stride: mach_rw.descriptor().default_rewind_stride, // 6
        max_bytes: 32 * 1024 * 1024,
        schema_version: NDS_SCHEMA_VERSION,
    });
    let mut dirty = [0u64; 16];
    let mut counter_at_frame_13 = 0u32;
    let mut fb_rw = OwnedFramebuffer::new_dual((256, 192), (256, 192));
    let mut aud_rw = NullAudioSink::default();

    for f in 1..=20u64 {
        let mut ctx = FrameContext::new(&input, &mut fb_rw, &mut aud_rw).with_present_video(false);
        mach_rw.run_frame(&mut ctx).unwrap();
        if f == 2 {
            // Drain initial all-dirty bits, then verify Frame 3 marks ONLY touched Main RAM page!
            mach_rw.take_dirty_pages(&mut dirty);
        } else if f == 3 {
            mach_rw.take_dirty_pages(&mut dirty);
            let count: u32 = dirty.iter().map(|w| w.count_ones()).sum();
            assert!(
                (1..=8).contains(&count),
                "expected sparse dirty pages, got {count}"
            );
        }
        rewind.record_machine_frame(&mut mach_rw, f, input).unwrap();
        if f == 13 {
            counter_at_frame_13 = read_main_u32(&mach_rw, 0x0210_0000);
        }
    }
    let landed = rewind.rewind_frames(7, &mut mach_rw, &mut fb_rw).unwrap();
    assert_eq!(landed, 13);
    assert_eq!(read_main_u32(&mach_rw, 0x0210_0000), counter_at_frame_13);

    // ---- DebugInspector (Dual CPU, 10 Memory Regions, Disasm, Breakpoints, 3D Telemetry) ----
    assert_eq!(mach_a.cpu_count(), 2);
    assert_eq!(mach_a.memory_regions().len(), 10);
    let r9 = mach_a.read_registers(0);
    let r7 = mach_a.read_registers(1);
    assert!(r9.iter().any(|r| r.name == "CP15_CTRL"));
    assert!(r7.iter().any(|r| r.name == "PC"));
    assert!(mach_a.write_register(0, "R0", 0x1234_5678));
    assert_eq!(mach_a.arm9().reg(0), 0x1234_5678);

    let dis9 = mach_a.disassemble(0, arm9_base, 3);
    let dis7 = mach_a.disassemble(1, arm7_base, 3);
    assert_eq!(dis9.len(), 3);
    assert_eq!(dis7.len(), 3);
    assert!(!dis9[0].text.is_empty());
    assert!(!dis7[0].text.is_empty());

    // Exercise read/write across all 10 memory regions
    for reg in mach_a.memory_regions() {
        let mut buf = [0u8; 4];
        assert_eq!(mach_a.read_memory(reg.id, 0, &mut buf), 4);
    }
    assert_eq!(
        mach_a.write_memory(0, 0x0010_0500, &[0xAA, 0xBB, 0xCC, 0xDD]),
        4
    );
    assert_eq!(read_main_u32(&mach_a, 0x0210_0500), 0xDDCC_BBAA);

    // Layer toggles + VideoDebugSnapshot 3D telemetry
    mach_a.set_ppu_layer_mask(false, layer_mask::ALL & !layer_mask::BG0);
    let vsnap = mach_a.inspect_video_state();
    assert!(!vsnap.layers[0].enabled); // Main BG0 toggled off
    assert!(vsnap
        .extra_registers
        .iter()
        .any(|r| r.name == "GX_ACTIVE_TRIS" && r.value == 1));
    assert!(vsnap
        .extra_registers
        .iter()
        .any(|r| r.name == "GX_WGP1_CMDS" && r.value >= 10));

    // Breakpoint + step_instruction probe test
    mach_a.reset(ResetKind::Hard);
    let bp_id = mach_a.set_breakpoint(0, arm9_base + 4, BreakpointKind::Execute);
    assert_eq!(mach_a.list_breakpoints().len(), 1);
    let mut probe = TraceCollector(Vec::new());
    {
        let mut ctx = FrameContext::new(&input, &mut fb_a, &mut aud_b).with_present_video(false);
        let st = mach_a.step_instruction(&mut ctx, Some(&mut probe)).unwrap();
        assert_eq!(st.hit_breakpoint, Some(bp_id));
    }
    assert_eq!(probe.0, vec![arm9_base]);
    mach_a.clear_breakpoint(bp_id);
    assert!(mach_a.list_breakpoints().is_empty());

    // ---- WasmulatorNds Hybrid ABI Control Methods ----
    let mut wasm_nds = WasmulatorNds::new();
    assert!(wasm_nds.descriptor_json().contains("\"NDS\""));
    wasm_nds.set_nds_3d_scale(4);
    assert_eq!(wasm_nds.bridge().machine().config().clamped_3d_scale(), 4);
    wasm_nds.set_lcd_color_correction(true);
    assert!(wasm_nds.bridge().machine().config().lcd_color_correction);
    wasm_nds.mount_media(0, &rom, false).unwrap();
    let audio_frames = wasm_nds.run_frame(0.5, true).unwrap();
    assert!(audio_frames >= 790);
    assert!(wasm_nds.gpu_cmd_buffer_len() > 0);
    let state_bytes = wasm_nds.save_state(true).unwrap();
    wasm_nds.load_state(&state_bytes, true).unwrap();
    let _ = wasm_nds.export_media(1);
}

// ---- Test 7: Native Release Performance Smoke (>= 5x Realtime / >= 300 FPS) ----

#[test]
fn native_performance_exceeds_5x_realtime() {
    let arm9_base = 0x0200_0000;
    let arm7_base = 0x0238_0000;

    // Realistic dual-CPU frame workload: ARM9 sets up 2D + submits 3D + VBlankIntrWait;
    // ARM7 runs a small work loop + audio + VBlankIntrWait.
    let mut a9 = ArmAsm::new(arm9_base);
    a9.ldr_lit(0, 0x0400_0000);
    a9.ldr_lit(1, 0x0001_0108);
    a9.str32(1, 0, 0);
    a9.mov_imm(1, 1 << 3);
    a9.str16(1, 0, 4);
    a9.ldr_lit(0, 0x0400_0210);
    a9.mov_imm(1, 1);
    a9.str32(1, 0, 0);

    let loop9 = a9.pc();
    // Small CPU work loop (~200 iterations per frame) + GX triangle + VBlankIntrWait
    a9.mov_imm(7, 200);
    let work9 = a9.pc();
    a9.add_imm(8, 8, 1);
    a9.emit(0xE257_7001); // SUBS R7, R7, #1
    a9.bne(work9);
    a9.ldr_lit(4, 0x0400_0400);
    a9.mov_imm(2, 0);
    a9.str32(2, 4, 0x40 << 2);
    a9.ldr_lit(3, (31 << 16) | (3 << 6));
    a9.str32(3, 4, 0x29 << 2);
    a9.str32(2, 4, 0x23 << 2);
    a9.str32(2, 4, 0x23 << 2);
    a9.ldr_lit(3, 0x0800);
    a9.str32(3, 4, 0x23 << 2);
    a9.str32(2, 4, 0x23 << 2);
    a9.ldr_lit(3, 0x0800_0000);
    a9.str32(3, 4, 0x23 << 2);
    a9.str32(2, 4, 0x23 << 2);
    a9.str32(2, 4, 0x41 << 2);
    a9.str32(2, 4, 0x50 << 2);
    a9.swi(0x05);
    a9.b(loop9);

    let mut a7 = ArmAsm::new(arm7_base);
    a7.ldr_lit(0, 0x0400_0004);
    a7.mov_imm(1, 1 << 3);
    a7.str16(1, 0, 0);
    a7.ldr_lit(0, 0x0400_0210);
    a7.mov_imm(1, 1);
    a7.str32(1, 0, 0);
    let loop7 = a7.pc();
    a7.mov_imm(7, 64);
    let work7 = a7.pc();
    a7.emit(0xE257_7001);
    a7.bne(work7);
    a7.swi(0x05);
    a7.b(loop7);

    let rom = build_nds_rom(
        "PERF_BENCH",
        arm9_base,
        &a9.finish(),
        arm7_base,
        &a7.finish(),
    );
    let mut machine = NdsMachine::new();
    machine.load_rom_bytes(rom).unwrap();

    let mut fb = OwnedFramebuffer::new_dual((256, 192), (256, 192));
    let mut audio = NullAudioSink::default();
    let mut gpu = GpuCommandBuffer::with_capacity(16384);
    let input = InputFrame::neutral();

    // Warm up block cache
    for _ in 0..5 {
        fb.begin_frame();
        gpu.clear();
        let mut ctx = FrameContext::new(&input, &mut fb, &mut audio).with_gpu_commands(&mut gpu);
        machine.run_frame(&mut ctx).unwrap();
    }

    let frames = 120u32;
    let start = Instant::now();
    for _ in 0..frames {
        fb.begin_frame();
        gpu.clear();
        let mut ctx = FrameContext::new(&input, &mut fb, &mut audio).with_gpu_commands(&mut gpu);
        machine.run_frame(&mut ctx).unwrap();
    }
    let elapsed = start.elapsed().as_secs_f64();
    let fps = f64::from(frames) / elapsed;
    let ms_per_frame = (elapsed * 1000.0) / f64::from(frames);
    eprintln!(
        "[NDS Perf] {frames} frames in {elapsed:.3}s => {fps:.1} FPS ({ms_per_frame:.3} ms/frame)"
    );

    #[cfg(not(debug_assertions))]
    {
        assert!(
            fps >= 300.0,
            "native release NDS throughput {fps:.1} FPS fell below 5x realtime (>= 300 FPS) budget!"
        );
    }
}

// ---- Test 8: Phase 4 Real-World QA Regression Suite (All 5 Root Causes) ----

#[test]
fn regression_pxi_init_lockstep_ipcsync_waitbyloop_completes_without_deadlock() {
    let arm9_base = 0x0200_0000;
    let arm7_base = 0x0238_0000;

    // Exact NitroSDK `PXI_Init` lockstep protocol:
    // - ARM7 counts R5 = 8 down to 0: writes `IPCSYNC7 = R5 << 8`, calls `SWI 0x03 WaitByLoop(250)`
    //   (~1000 cycles), checks ARM9 echo `(IPCSYNC7 & 0xF) == R5`, resets `R5 = 8` on mismatch!
    // - ARM9 polls `R0 = IPCSYNC9 & 0xF`, echoes `IPCSYNC9 = R0 << 8`, exits once `R0 == 0`
    //   after having observed `8`.
    let mut a9 = ArmAsm::new(arm9_base);
    a9.ldr_lit(4, 0x0400_0180); // IPCSYNC9
    a9.mov_imm(5, 0); // saw_eight flag
    let wait_8 = a9.pc();
    a9.ldr16(0, 4, 0);
    a9.and_imm(0, 0, 0x0F);
    a9.lsl_imm(1, 0, 8);
    a9.str16(1, 4, 0); // echo R0 << 8
    a9.emit(0xE350_0008); // CMP R0, #8
    a9.bne(wait_8);
    a9.mov_imm(5, 1);

    let loop9 = a9.pc();
    a9.ldr16(0, 4, 0);
    a9.and_imm(0, 0, 0x0F);
    a9.lsl_imm(1, 0, 8);
    a9.str16(1, 4, 0); // echo R0 << 8
    a9.emit(0xE350_0000); // CMP R0, #0
    a9.bne(loop9);

    // Record ARM9 PXI_Init completion sentinel at 0x0210_0000
    a9.ldr_lit(6, 0x0210_0000);
    a9.ldr_lit(1, 0x5058_4939); // "PXI9"
    a9.str32(1, 6, 0);
    a9.str32(5, 6, 4);
    let h9 = a9.pc();
    a9.swi(0x06);
    a9.b(h9);

    let mut a7 = ArmAsm::new(arm7_base);
    a7.ldr_lit(8, 0x0400_0180); // IPCSYNC7
    a7.mov_imm(6, 8); // reset value = 8
    a7.mov_imm(5, 8); // R5 = 8..0 countdown
    let loop7 = a7.pc();
    a7.lsl_imm(1, 5, 8);
    a7.str16(1, 8, 0); // write R5 << 8 to IPCSYNC7 -> triggers ipc_sync_wakeup yield!
    a7.mov_imm(0, 250); // R0 = 250 -> WaitByLoop(250) = 1000 cycles
    a7.swi(0x03);
    a7.ldr16(2, 8, 0);
    a7.and_imm(2, 2, 0x0F);
    a7.emit(0xE152_0005); // CMP R2, R5
    let match_ok = a7.pc() + 12;
    a7.b_cond(0x0, match_ok); // BEQ match_ok
    a7.emit(0xE1A0_5006); // MOV R5, R6 (mismatch -> reset R5 = 8!)
    a7.b(loop7);
    // match_ok:
    a7.emit(0xE255_5001); // SUBS R5, R5, #1
    a7.b_cond(0xA, loop7); // BGE loop7 (while R5 >= 0)

    // Record ARM7 PXI_Init completion sentinel at 0x0210_0008
    a7.ldr_lit(6, 0x0210_0008);
    a7.ldr_lit(1, 0x5058_4937); // "PXI7"
    a7.str32(1, 6, 0);
    let h7 = a7.pc();
    a7.swi(0x06);
    a7.b(h7);

    let rom = build_nds_rom("PXI_SYNC", arm9_base, &a9.finish(), arm7_base, &a7.finish());
    let mut machine = NdsMachine::new();
    machine.load_rom_bytes(rom).unwrap();

    let mut fb = OwnedFramebuffer::new_dual((256, 192), (256, 192));
    let mut audio = NullAudioSink::default();
    let input = InputFrame::neutral();

    let mut ctx = FrameContext::new(&input, &mut fb, &mut audio).with_present_video(false);
    machine.run_frame(&mut ctx).unwrap();

    assert_eq!(
        read_main_u32(&machine, 0x0210_0000),
        0x5058_4939,
        "ARM9 PXI_Init lockstep must complete cleanly in frame 1"
    );
    assert_eq!(read_main_u32(&machine, 0x0210_0004), 1);
    assert_eq!(
        read_main_u32(&machine, 0x0210_0008),
        0x5058_4937,
        "ARM7 PXI_Init lockstep must complete cleanly in frame 1"
    );
    // Verify WaitByLoop(250) accounted >= 9 * 1000 = 9000 ARM7 cycles before halting.
    assert!(machine.arm7().cycles() >= 9_000);
}

#[test]
fn regression_cart_dma_ahb_itcm_protection_spi_auto_and_powcnt1_3d_target() {
    let arm9_base = 0x0200_0000;
    let arm7_base = 0x0238_0000;

    let mut a9 = ArmAsm::new(arm9_base);

    // 1. Copy a small ARM function into ITCM at 0x0000_0000 (`LDR R0, =0x1357_2468; BX LR` via
    //    `MOV R0, #0x42; ADD R0, R0, #0x10; BX LR`), then DMA-write 0x7FFF_7FFF to dst=0x0000_0000
    //    (Wish Room / Hotel Dusk pattern) and invoke the ITCM function via `BLX` / `MOV LR, PC; BX`!
    a9.ldr_lit(4, 0x0000_0000);
    a9.ldr_lit(1, 0xE3A0_0042); // MOV R0, #0x42
    a9.str32(1, 4, 0);
    a9.ldr_lit(1, 0xE280_0010); // ADD R0, R0, #0x10
    a9.str32(1, 4, 4);
    a9.ldr_lit(1, 0xE12F_FF1E); // BX LR
    a9.str32(1, 4, 8);

    // Prepare white palette source at 0x0211_0000 & DMA3-copy 64 words to dst=0x0000_0000
    a9.ldr_lit(5, 0x0211_0000);
    a9.ldr_lit(1, 0x7FFF_7FFF);
    a9.str32(1, 5, 0);
    a9.str32(1, 5, 4);
    a9.str32(1, 5, 8);
    a9.ldr_lit(6, 0x0400_00D4); // DMA3SAD
    a9.str32(5, 6, 0);
    a9.mov_imm(1, 0);
    a9.str32(1, 6, 4); // DMA3DAD = 0x0000_0000 (ITCM!)
    a9.ldr_lit(1, (1 << 31) | (1 << 26) | 4);
    a9.str32(1, 6, 8); // DMA3CNT = immediate 32-bit

    // Call ITCM function at 0x0000_0000 -> R0 must equal 0x52 (proving ITCM survived DMA!)
    a9.mov_imm(3, 0);
    a9.emit(0xE1A0_E00F); // MOV LR, PC
    a9.bx(3);
    a9.ldr_lit(7, 0x0210_0000);
    a9.str32(0, 7, 0); // [0x0210_0000] = 0x52

    // 2. 16-bit STRH writes to DMA3FILL (`0x0400_00EC` / `0x0400_00EE`) + DMA3 fixed-src fill
    a9.ldr_lit(6, 0x0400_00EC);
    a9.ldr_lit(1, 0x55AA);
    a9.str16(1, 6, 0);
    a9.ldr_lit(1, 0xBEEF);
    a9.str16(1, 6, 2);
    a9.ldr_lit(5, 0x0400_00D4);
    a9.str32(6, 5, 0); // DMA3SAD = DMA3FILL
    a9.ldr_lit(1, 0x0210_0010);
    a9.str32(1, 5, 4); // DMA3DAD
    a9.ldr_lit(1, (1 << 31) | (1 << 26) | (2 << 23) | 2);
    a9.str32(1, 5, 8); // DMA3CNT

    // 3. DS Cartridge DMA2 (timing=5, repeat=1, count=1) draining full 512 B + GAMECARD_DONE IRQ bit 19
    a9.ldr_lit(4, 0x0400_01A0);
    a9.ldr_lit(1, (1 << 15) | (1 << 14)); // Slot enable + IRQ enable
    a9.str16(1, 4, 0);
    a9.ldr_lit(5, 0x0400_00C8); // DMA2SAD
    a9.ldr_lit(1, 0x0410_0010);
    a9.str32(1, 5, 0);
    a9.ldr_lit(1, 0x0212_0000);
    a9.str32(1, 5, 4);
    a9.ldr_lit(
        1,
        (1 << 31) | (5 << 27) | (1 << 26) | (1 << 25) | (2 << 23) | 1,
    );
    a9.str32(1, 5, 8);
    // 0xB7 read 512 B from ROM offset 0x0000_C000
    a9.ldr_lit(1, u32::from_le_bytes([0xB7, 0x00, 0x00, 0xC0]));
    a9.str32(1, 4, 0x08);
    a9.mov_imm(1, 0);
    a9.str32(1, 4, 0x0C);
    a9.ldr_lit(1, (1 << 31) | (1 << 24));
    a9.str32(1, 4, 0x04); // ROMCTRL -> triggers multi-burst DMA2!
                          // Latch IF9 into [0x0210_0020] to prove GAMECARD_DONE (bit 19) fired!
    a9.ldr_lit(5, 0x0400_0214);
    a9.ldr32(1, 5, 0);
    a9.str32(1, 7, 0x20);

    // 4. SpiBackup Auto deferred detection (no .sav mounted!) — 64K EEPROM 2B-addr write + verify!
    // WREN (0x06)
    a9.ldr_lit(1, (1 << 15) | (1 << 13));
    a9.str16(1, 4, 0);
    a9.mov_imm(2, 0x06);
    a9.str8(2, 4, 2);
    // WRITE (0x02) addr 0xF730 + 4 bytes [0xDE, 0xAD, 0xBE, 0xEF] (len after op = 6 -> Eeprom64K!)
    a9.ldr_lit(1, (1 << 15) | (1 << 13) | (1 << 6)); // hold CS
    a9.str16(1, 4, 0);
    a9.mov_imm(2, 0x02);
    a9.str8(2, 4, 2);
    a9.mov_imm(2, 0xF7);
    a9.str8(2, 4, 2);
    a9.mov_imm(2, 0x30);
    a9.str8(2, 4, 2);
    a9.mov_imm(2, 0xDE);
    a9.str8(2, 4, 2);
    a9.mov_imm(2, 0xAD);
    a9.str8(2, 4, 2);
    a9.mov_imm(2, 0xBE);
    a9.str8(2, 4, 2);
    a9.ldr_lit(1, (1 << 15) | (1 << 13)); // release CS on last byte
    a9.str16(1, 4, 0);
    a9.mov_imm(2, 0xEF);
    a9.str8(2, 4, 2);
    // READ (0x03) addr 0xF730 + 4 dummy bytes and store packed word at [0x0210_0024]
    a9.ldr_lit(1, (1 << 15) | (1 << 13) | (1 << 6));
    a9.str16(1, 4, 0);
    a9.mov_imm(2, 0x03);
    a9.str8(2, 4, 2);
    a9.mov_imm(2, 0xF7);
    a9.str8(2, 4, 2);
    a9.mov_imm(2, 0x30);
    a9.str8(2, 4, 2);
    a9.mov_imm(2, 0);
    a9.str8(2, 4, 2);
    a9.ldr8(8, 4, 2); // b0 = 0xDE
    a9.str8(2, 4, 2);
    a9.ldr8(9, 4, 2); // b1 = 0xAD
    a9.lsl_imm(9, 9, 8);
    a9.orr_reg(8, 8, 9);
    a9.str8(2, 4, 2);
    a9.ldr8(9, 4, 2); // b2 = 0xBE
    a9.lsl_imm(9, 9, 16);
    a9.orr_reg(8, 8, 9);
    a9.ldr_lit(1, (1 << 15) | (1 << 13)); // release CS on last dummy byte
    a9.str16(1, 4, 0);
    a9.str8(2, 4, 2);
    a9.ldr8(9, 4, 2); // b3 = 0xEF
    a9.lsl_imm(9, 9, 24);
    a9.orr_reg(8, 8, 9);
    a9.str32(8, 7, 0x24);

    // 5. Set up 3D triangle + Engine A BG0-3D enabled, with POWCNT1 bit 15 = 0 (Bottom Screen!)
    a9.ldr_lit(0, 0x0400_0000);
    a9.ldr_lit(1, 0x0001_0108); // Display Mode 1 | BG0 | BG0_3D
    a9.str32(1, 0, 0);
    a9.ldr_lit(0, 0x0400_0304); // POWCNT1
    a9.ldr_lit(1, 0x020F); // bit 15 = 0 -> Engine A (and 3D!) on Display 1 (Bottom Screen)
    a9.str16(1, 0, 0);
    a9.ldr_lit(4, 0x0400_0400);
    a9.mov_imm(2, 0);
    a9.ldr_lit(3, (31 << 16) | (3 << 6));
    a9.str32(3, 4, 0x29 << 2); // POLYGON_ATTR (latched at BEGIN_VTXS)
    a9.str32(2, 4, 0x40 << 2); // BEGIN_VTXS
    a9.str32(2, 4, 0x23 << 2);
    a9.str32(2, 4, 0x23 << 2);
    a9.ldr_lit(3, 0x0800);
    a9.str32(3, 4, 0x23 << 2);
    a9.str32(2, 4, 0x23 << 2);
    a9.ldr_lit(3, 0x0800_0000);
    a9.str32(3, 4, 0x23 << 2);
    a9.str32(2, 4, 0x23 << 2);
    a9.str32(2, 4, 0x41 << 2); // END_VTXS
    a9.str32(2, 4, 0x50 << 2); // SWAP_BUFFERS

    let h9 = a9.pc();
    a9.swi(0x06);
    a9.b(h9);

    let mut a7 = ArmAsm::new(arm7_base);
    let h7 = a7.pc();
    a7.swi(0x06);
    a7.b(h7);

    let mut rom = build_nds_rom("QA_REGR5", arm9_base, &a9.finish(), arm7_base, &a7.finish());
    // Fill ROM offset 0x0000_C000..0x0000_C200 (512 B) with unique deterministic words
    for i in 0..128u32 {
        let off = 0xC000 + (i as usize) * 4;
        rom[off..off + 4].copy_from_slice(&(0xC0DE_0000 | i).to_le_bytes());
    }

    let mut machine = NdsMachine::new();
    machine.load_rom_bytes(rom).unwrap();

    let mut fb = OwnedFramebuffer::new_dual((256, 192), (256, 192));
    let mut audio = NullAudioSink::default();
    let mut gpu = GpuCommandBuffer::with_capacity(8192);
    let input = InputFrame::neutral();

    let stats1 = {
        fb.begin_frame();
        gpu.clear();
        let mut ctx = FrameContext::new(&input, &mut fb, &mut audio).with_gpu_commands(&mut gpu);
        machine.run_frame(&mut ctx).unwrap()
    };

    // Assert #4: ITCM code survived DMA write to 0x0000_0000 & 16-bit DMA3FILL worked!
    assert_eq!(read_main_u32(&machine, 0x0210_0000), 0x52);
    assert_eq!(read_main_u32(&machine, 0x0210_0010), 0xBEEF_55AA);
    assert_eq!(read_main_u32(&machine, 0x0210_0014), 0xBEEF_55AA);

    // Assert #1: DS Cart DMA2 drained ALL 512 B (128 words) and fired GAMECARD_DONE IRQ bit 19!
    assert_ne!(read_main_u32(&machine, 0x0210_0020) & (1 << 19), 0);
    for i in 0..128u32 {
        assert_eq!(
            read_main_u32(&machine, 0x0212_0000 + i * 4),
            0xC0DE_0000 | i
        );
    }

    // Assert #3: SpiBackup Auto detected Eeprom64K with no .sav and verified exact round-trip!
    assert_eq!(
        machine
            .bus()
            .cart
            .as_ref()
            .unwrap()
            .spi_backup()
            .chip_type(),
        wasmulator_nds::SaveBackupType::Eeprom64K
    );
    assert_eq!(read_main_u32(&machine, 0x0210_0024), 0xEFBE_ADDE);

    // Assert #5a: POWCNT1 bit 15 = 0 emits BeginPass(render_target_id = 1) (Bottom Screen!)
    assert!(stats1.gpu_command_bytes > 12);
    let begin1 = gpu
        .iter()
        .find(|c| c.opcode == GpuCommandOpcode::BeginPass)
        .expect("expected BeginPass when Engine A BG0-3D is active");
    let target_id_1 = u32::from_le_bytes(begin1.payload[0..4].try_into().unwrap());
    assert_eq!(target_id_1, 1, "POWCNT1 bit 15 = 0 must target Display 1");

    // Assert #5b: POWCNT1 bit 15 = 1 emits BeginPass(render_target_id = 0) (Top Screen!)
    machine.bus_mut().ppu2d.powcnt1 = 0x820F;
    let stats2 = {
        fb.begin_frame();
        gpu.clear();
        let mut ctx = FrameContext::new(&input, &mut fb, &mut audio).with_gpu_commands(&mut gpu);
        machine.run_frame(&mut ctx).unwrap()
    };
    assert!(stats2.gpu_command_bytes > 12);
    let begin2 = gpu
        .iter()
        .find(|c| c.opcode == GpuCommandOpcode::BeginPass)
        .expect("expected BeginPass with POWCNT1 bit 15 = 1");
    let target_id_2 = u32::from_le_bytes(begin2.payload[0..4].try_into().unwrap());
    assert_eq!(target_id_2, 0, "POWCNT1 bit 15 = 1 must target Display 0");

    // Assert #5c: Disabling Engine A BG0-3D (bit 3), BG0 (bit 8), forced blank (bit 7), or
    // display mode != 1 emits an EMPTY GpuCommandBuffer so Web clears any stale 3D overlay!
    for dispcnt_off in [
        0x0001_0100u32, // BG0 enabled, BG0-3D bit 3 OFF
        0x0001_0008u32, // BG0-3D bit 3 ON, BG0 bit 8 OFF
        0x0001_0188u32, // Forced blank bit 7 ON
        0x0000_0108u32, // Display mode 0 (Off)
        0x0002_0108u32, // Display mode 2 (Direct VRAM)
    ] {
        machine.bus_mut().ppu2d.engine_a.dispcnt = dispcnt_off;
        let stats_off = {
            fb.begin_frame();
            gpu.clear();
            let mut ctx =
                FrameContext::new(&input, &mut fb, &mut audio).with_gpu_commands(&mut gpu);
            machine.run_frame(&mut ctx).unwrap()
        };
        assert!(
            gpu.is_empty(),
            "expected empty GpuCommandBuffer for DISPCNT_A=0x{dispcnt_off:08X}"
        );
        assert_eq!(gpu.command_count(), 0);
        assert_eq!(stats_off.gpu_command_bytes, 0);
    }
}

#[test]
fn regression_dispcapcnt_mode2_source_a_2d_3d_cli_and_web() {
    let arm9_base = 0x0200_0000;
    let arm7_base = 0x0238_0000;

    // Clean-room dual-screen 3D pattern (Dragon Quest IV/V/VI):
    // - VRAM Bank D mapped to LCDC (`0x80`) and pre-filled with green (`0x83E0`).
    // - Engine A backdrop = blue (`0x7C00`), MASTER_BRIGHT_A = 50% darken (`(2<<14)|8`),
    //   DISPCNT_A = Mode 2 reading Bank D + BG0 + BG0_3D (`0x000E_0108`).
    // - DISPCAPCNT = Active | Blend(EVA=16, EVB=0) | 256x192 | Bank D | Source A 2D+3D (`0xC033_0010`).
    // - GX3D submits a centered red triangle covering (128, 96) with transparent clear color.
    let mut a9 = ArmAsm::new(arm9_base);

    // Map VRAM Bank D -> LCDC (`0x80`, ARM9 LCDC address `0x0686_0000`)
    a9.ldr_lit(0, 0x0400_0240);
    a9.mov_imm(1, 0x80);
    a9.str8(1, 0, 3); // VRAMCNT_D = 0x80

    // Pre-fill Bank D pixel (0, 0) and (128, 96) with bright green (`0x83E0`)
    a9.ldr_lit(0, 0x0686_0000);
    a9.ldr_lit(1, 0x83E0);
    a9.str16(1, 0, 0); // (0, 0)
    a9.ldr_lit(0, 0x0686_0000 + (96 * 256 + 128) * 2);
    a9.str16(1, 0, 0); // (128, 96)

    // Engine A backdrop = bright blue (`0x7C00`), MASTER_BRIGHT_A = 50% darken (`0x8008`)
    a9.ldr_lit(0, 0x0500_0000);
    a9.ldr_lit(1, 0x7C00);
    a9.str16(1, 0, 0);
    a9.ldr_lit(0, 0x0400_0000);
    a9.ldr_lit(1, 0x000E_0108); // Mode 2 (Bank D) | BG0 | BG0_3D
    a9.str32(1, 0, 0);
    a9.ldr_lit(1, (2 << 14) | 8);
    a9.str16(1, 0, 0x6C); // MASTER_BRIGHT_A = 50% darken

    // DISPCAPCNT: Active | Mode 2 (Blend) | 256x192 | Bank D | Source A 2D+3D | EVA=16, EVB=0
    a9.ldr_lit(1, 0xC033_0010);
    a9.str32(1, 0, 0x64);

    // GX 3D setup + centered red triangle + SWAP_BUFFERS
    a9.mov_imm(1, 0x09);
    a9.str16(1, 0, 0x60); // DISP3DCNT
    a9.ldr_lit(0, 0x0400_0350);
    a9.mov_imm(1, 0);
    a9.str32(1, 0, 0); // CLEAR_COLOR alpha=0
    a9.ldr_lit(1, 0x7FFF);
    a9.str16(1, 0, 4); // CLEAR_DEPTH

    a9.ldr_lit(4, 0x0400_0400);
    a9.mov_imm(1, 0);
    a9.str32(1, 4, 0x10 << 2); // MTX_MODE = Projection
    a9.str32(1, 4, 0x15 << 2); // MTX_IDENTITY
    a9.mov_imm(1, 2);
    a9.str32(1, 4, 0x10 << 2); // MTX_MODE = Pos+Vec
    a9.str32(1, 4, 0x15 << 2); // MTX_IDENTITY
    a9.ldr_lit(1, (191 << 24) | (255 << 16));
    a9.str32(1, 4, 0x60 << 2); // VIEWPORT 0,0..255,191
    a9.ldr_lit(1, (31 << 16) | (3 << 6)); // POLYGON_ATTR: alpha=31, front+back
    a9.str32(1, 4, 0x29 << 2);
    a9.mov_imm(1, 0);
    a9.str32(1, 4, 0x2A << 2); // TEXIMAGE_PARAM = untextured

    a9.mov_imm(1, 0);
    a9.str32(1, 4, 0x40 << 2); // BEGIN_VTXS (Triangles)
    a9.mov_imm(1, 0x1F); // COLOR = pure red
    a9.str32(1, 4, 0x20 << 2);
    a9.ldr_lit(
        1,
        ((-2048i16 as u16) as u32) | (((-2048i16 as u16) as u32) << 16),
    );
    a9.str32(1, 4, 0x23 << 2);
    a9.mov_imm(2, 0);
    a9.str32(2, 4, 0x23 << 2);
    a9.ldr_lit(
        1,
        ((2048i16 as u16) as u32) | (((-2048i16 as u16) as u32) << 16),
    );
    a9.str32(1, 4, 0x23 << 2);
    a9.str32(2, 4, 0x23 << 2);
    a9.ldr_lit(1, ((2048i16 as u16) as u32) << 16);
    a9.str32(1, 4, 0x23 << 2);
    a9.str32(2, 4, 0x23 << 2);
    a9.str32(2, 4, 0x41 << 2); // END_VTXS
    a9.mov_imm(1, 2);
    a9.str32(1, 4, 0x50 << 2); // SWAP_BUFFERS

    let h9 = a9.pc();
    a9.swi(0x06);
    a9.b(h9);

    let mut a7 = ArmAsm::new(arm7_base);
    let h7 = a7.pc();
    a7.swi(0x06);
    a7.b(h7);

    let rom = build_nds_rom(
        "MODE2_CAP",
        arm9_base,
        &a9.finish(),
        arm7_base,
        &a7.finish(),
    );
    let center_px = 96 * 256 + 128;

    for use_gpu_commands in [false, true] {
        let mut machine = NdsMachine::new();
        machine.load_rom_bytes(rom.clone()).unwrap();

        let mut fb = OwnedFramebuffer::new_dual((256, 192), (256, 192));
        let mut audio = NullAudioSink::default();
        let mut gpu = GpuCommandBuffer::with_capacity(8192);
        let input = InputFrame::neutral();

        // Frame 0: ARM9 configures Mode 2, Bank D green, DISPCAPCNT, and commits 3D SWAP_BUFFERS.
        // Frame 1: latches DISPCAPCNT at scanline 0, displays existing green Bank D on Mode 2 LCD,
        //          and captures pre-MASTER_BRIGHT 2D+3D (blue backdrop + red 3D triangle) into Bank D!
        for frame_idx in 0..2 {
            fb.begin_frame();
            gpu.clear();
            let stats = if use_gpu_commands {
                let mut ctx =
                    FrameContext::new(&input, &mut fb, &mut audio).with_gpu_commands(&mut gpu);
                machine.run_frame(&mut ctx).unwrap()
            } else {
                let mut ctx = FrameContext::new(&input, &mut fb, &mut audio);
                machine.run_frame(&mut ctx).unwrap()
            };

            if use_gpu_commands {
                // Mode 2 keeps engine_a_bg0_3d_active() == false so Web clears live 3D overlay!
                assert!(
                    gpu.is_empty(),
                    "frame {frame_idx}: Mode 2 must emit empty GpuCommandBuffer on Web"
                );
                assert_eq!(stats.gpu_command_bytes, 0);
            }
        }

        // Frame 1 LCD output must have read pre-existing green Bank D (50% darkened by MASTER_BRIGHT)
        // cleanly BEFORE DISPCAPCNT overwrote Bank D!
        let top_f1 = fb.presented_pixels(0).unwrap();
        assert!(
            top_f1[0] == 0 && top_f1[1] > 100 && top_f1[1] < 145 && top_f1[2] == 0,
            "use_gpu={use_gpu_commands}: expected darkened green at (0,0), got {:?}",
            &top_f1[0..4]
        );
        let f1_center = &top_f1[center_px * 4..center_px * 4 + 4];
        assert!(
            f1_center[0] == 0 && f1_center[1] > 100 && f1_center[1] < 145 && f1_center[2] == 0,
            "use_gpu={use_gpu_commands}: expected darkened green at center, got {f1_center:?}"
        );

        // VRAM Bank D must now contain full-brightness PRE-MASTER_BRIGHT 2D+3D capture:
        // (0, 0) = blue 2D backdrop (`0xFC00`), (128, 96) = red 3D triangle (`0x801F`)!
        let bank_d = machine.bus().vram.bank_slice(3);
        let cap_corner = u16::from_le_bytes([bank_d[0], bank_d[1]]);
        let cap_center = u16::from_le_bytes([bank_d[center_px * 2], bank_d[center_px * 2 + 1]]);
        assert_eq!(
            cap_corner, 0xFC00,
            "use_gpu={use_gpu_commands}: expected pre-MASTER_BRIGHT blue backdrop in Bank D (0,0)"
        );
        assert_eq!(
            cap_center, 0x801F,
            "use_gpu={use_gpu_commands}: expected pre-MASTER_BRIGHT red 3D triangle in Bank D (128,96)"
        );

        // Frame 2: Mode 2 LCD now displays the newly captured Bank D frame (darkened 50% by MASTER_BRIGHT):
        // (0, 0) = darkened blue, (128, 96) = darkened red!
        fb.begin_frame();
        gpu.clear();
        if use_gpu_commands {
            let mut ctx =
                FrameContext::new(&input, &mut fb, &mut audio).with_gpu_commands(&mut gpu);
            machine.run_frame(&mut ctx).unwrap();
            assert!(gpu.is_empty());
        } else {
            let mut ctx = FrameContext::new(&input, &mut fb, &mut audio);
            machine.run_frame(&mut ctx).unwrap();
        }
        let top_f2 = fb.presented_pixels(0).unwrap();
        assert!(
            top_f2[0] == 0 && top_f2[1] == 0 && top_f2[2] > 100 && top_f2[2] < 145,
            "use_gpu={use_gpu_commands}: expected darkened captured blue at (0,0), got {:?}",
            &top_f2[0..4]
        );
        let f2_center = &top_f2[center_px * 4..center_px * 4 + 4];
        assert!(
            f2_center[0] > 100 && f2_center[0] < 145 && f2_center[1] == 0 && f2_center[2] == 0,
            "use_gpu={use_gpu_commands}: expected darkened captured red 3D at center, got {f2_center:?}"
        );
    }
}

#[test]
fn regression_exact_48khz_audio_ratio_and_arm7_sound_swis() {
    let arm9_base = 0x0200_0000;
    let arm7_base = 0x0238_0000;

    let mut a9 = ArmAsm::new(arm9_base);
    let h9 = a9.pc();
    a9.swi(0x06);
    a9.b(h9);

    // ARM7 executes SWI 0x1A (GetSineTable), SWI 0x1B (GetPitchTable), SWI 0x1C (GetVolumeTable)
    // and stores results into Main RAM at 0x0210_0000..0x0210_0028.
    let mut a7 = ArmAsm::new(arm7_base);
    a7.ldr_lit(6, 0x0210_0000);

    // SWI 0x1A(0x3F) -> 0x7FF5
    a7.mov_imm(0, 0x3F);
    a7.swi(0x1A);
    a7.str32(0, 6, 0x00);

    // SWI 0x1B(0x040) -> 0x0F39, SWI 0x1B(0x2FF) -> 0xFF8A
    a7.mov_imm(0, 0x40);
    a7.swi(0x1B);
    a7.str32(0, 6, 0x04);
    a7.ldr_lit(0, 0x2FF);
    a7.swi(0x1B);
    a7.str32(0, 6, 0x08);

    // SWI 0x1C boundary transitions: 0->0, 482->127, 483->32, 602->126, 603->64, 662->126, 663->64, 723->127
    for (slot, idx) in [
        (0x0Cu16, 0u32),
        (0x10, 482),
        (0x14, 483),
        (0x18, 602),
        (0x1C, 603),
        (0x20, 662),
        (0x24, 663),
        (0x28, 723),
    ] {
        a7.ldr_lit(0, idx);
        a7.swi(0x1C);
        a7.str32(0, 6, slot);
    }

    let h7 = a7.pc();
    a7.swi(0x06);
    a7.b(h7);

    let rom = build_nds_rom(
        "SND_SWI_RATE",
        arm9_base,
        &a9.finish(),
        arm7_base,
        &a7.finish(),
    );
    let mut machine = NdsMachine::new();
    machine.load_rom_bytes(rom).unwrap();

    let mut fb = OwnedFramebuffer::new_dual((256, 192), (256, 192));
    let mut audio = NullAudioSink::default();
    let input = InputFrame::neutral();

    let mut total_audio_frames = 0u64;
    for _ in 0..120 {
        let mut ctx = FrameContext::new(&input, &mut fb, &mut audio).with_present_video(false);
        let stats = machine.run_frame(&mut ctx).unwrap();
        total_audio_frames += u64::from(stats.audio_frames_produced);
    }

    // Verify ARM7 SWI 0x1A / 0x1B / 0x1C live CPU dispatch results
    assert_eq!(read_main_u32(&machine, 0x0210_0000), 0x7FF5);
    assert_eq!(read_main_u32(&machine, 0x0210_0004), 0x0F39);
    assert_eq!(read_main_u32(&machine, 0x0210_0008), 0xFF8A);
    assert_eq!(read_main_u32(&machine, 0x0210_000C), 0);
    assert_eq!(read_main_u32(&machine, 0x0210_0010), 127);
    assert_eq!(read_main_u32(&machine, 0x0210_0014), 32);
    assert_eq!(read_main_u32(&machine, 0x0210_0018), 126);
    assert_eq!(read_main_u32(&machine, 0x0210_001C), 64);
    assert_eq!(read_main_u32(&machine, 0x0210_0020), 126);
    assert_eq!(read_main_u32(&machine, 0x0210_0024), 64);
    assert_eq!(read_main_u32(&machine, 0x0210_0028), 127);

    // Exact 48 kHz ratio over 120 NDS frames:
    // 120 * (48_000 * 560_190 / 33_513_982) = 96_279.05 frames (~802.325 frames/vidframe).
    // Previously with integer 32_768 Hz this drifted to ~96_163 (-116 frames / -0.12%).
    let expected = 120.0 * 48_000.0 * (wasmulator_nds::NDS_FPS_DEN as f64)
        / (wasmulator_nds::NDS_FPS_NUM as f64);
    let diff = (total_audio_frames as f64 - expected).abs();
    assert!(
        diff <= 20.0,
        "expected ~{expected:.1} 48kHz audio frames over 120 frames, got {total_audio_frames} (diff={diff:.1})"
    );
}

#[test]
fn regression_dq4_web_2d_over_3d_alpha_mask_and_empty_wgp1_skip() {
    let arm9_base = 0x0200_0000;
    let arm7_base = 0x0238_0000;

    // Reproduce DQ4 Save Menu setup:
    // - Engine A on Bottom Screen (POWCNT1 bit 15 = 0), Mode 1, BG0=3D (prio 3), BG1 (prio 0)
    // - BG1 draws a red 8x8 tile at (0,0)..(7,7); rest of screen is backdrop
    // - MASTER_BRIGHT_A = 25% darken (must preserve 0/255 alpha mask!)
    // - 0 active 3D triangles!
    let mut a9 = ArmAsm::new(arm9_base);
    a9.ldr_lit(0, 0x0400_0240);
    a9.mov_imm(1, 0x81);
    a9.str8(1, 0, 0); // VRAMCNT_A -> Engine A BG
    a9.ldr_lit(0, 0x0500_0000);
    a9.ldr_lit(1, 0x7C00); // backdrop = blue
    a9.str16(1, 0, 0);
    a9.ldr_lit(1, 0x001F); // color 1 = red
    a9.str16(1, 0, 2);
    // Tile 1 = solid color 1 at 0x0600_0020..0x0600_0040
    a9.ldr_lit(0, 0x0600_0020);
    a9.ldr_lit(1, 0x1111_1111);
    for off in (0..32u16).step_by(4) {
        a9.str32(1, 0, off);
    }
    // Screen block 1 (`0x0600_0800`): tile 1 at (0, 0)
    a9.ldr_lit(0, 0x0600_0800);
    a9.mov_imm(1, 1);
    a9.str16(1, 0, 0);

    a9.ldr_lit(0, 0x0400_0000);
    a9.ldr_lit(1, 0x0001_0308); // Mode 1 | BG0 | BG1 | BG0_3D
    a9.str32(1, 0, 0);
    a9.mov_imm(1, 3);
    a9.str16(1, 0, 0x08); // BG0CNT prio 3 (behind BG1)
    a9.ldr_lit(1, 1 << 8); // BG1CNT screen base 1, prio 0 (in front of BG0)
    a9.str16(1, 0, 0x0A);
    a9.ldr_lit(1, (2 << 14) | 4); // MASTER_BRIGHT_A darken 25%
    a9.str16(1, 0, 0x6C);
    a9.ldr_lit(0, 0x0400_0304);
    a9.ldr_lit(1, 0x020F); // POWCNT1: Engine A on Display 1 (Bottom Screen)
    a9.str16(1, 0, 0);

    // Initially CLEAR_COLOR has alpha=0 (transparent) with 0 active triangles -> empty WGP1 skip!
    a9.ldr_lit(0, 0x0400_0350);
    a9.mov_imm(1, 0);
    a9.str32(1, 0, 0);

    let h9 = a9.pc();
    a9.swi(0x06);
    a9.b(h9);

    let mut a7 = ArmAsm::new(arm7_base);
    let h7 = a7.pc();
    a7.swi(0x06);
    a7.b(h7);

    let rom = build_nds_rom(
        "DQ4_MASK_WGP1",
        arm9_base,
        &a9.finish(),
        arm7_base,
        &a7.finish(),
    );
    let mut machine = NdsMachine::new();
    machine.load_rom_bytes(rom).unwrap();

    let mut fb = OwnedFramebuffer::new_dual((256, 192), (256, 192));
    let mut audio = NullAudioSink::default();
    let mut gpu = GpuCommandBuffer::with_capacity(4096);
    let input = InputFrame::neutral();

    // Frame 0: clear_alpha == 0 + 0 tris -> Web skips emitting empty WGP1 pass!
    // Engine A is on Display 1 (Bottom Screen): BG1 tile at (2,2) gets alpha=255, backdrop at (20,2) gets alpha=0.
    fb.begin_frame();
    gpu.clear();
    let stats_empty = {
        let mut ctx = FrameContext::new(&input, &mut fb, &mut audio).with_gpu_commands(&mut gpu);
        machine.run_frame(&mut ctx).unwrap()
    };
    assert!(
        gpu.is_empty(),
        "empty transparent 3D frame must skip WGP1 emission"
    );
    assert_eq!(stats_empty.gpu_command_bytes, 0);

    let bot_web = fb.presented_pixels(1).unwrap();
    let p_menu = &bot_web[(2 * 256 + 2) * 4..(2 * 256 + 2) * 4 + 4];
    let p_backdrop = &bot_web[(2 * 256 + 20) * 4..(2 * 256 + 20) * 4 + 4];
    assert_eq!(
        p_menu[3], 255,
        "BG1 prio 0 over BG0 prio 3 must set alpha=255"
    );
    assert!(
        p_menu[0] > 160 && p_menu[0] < 210,
        "MASTER_BRIGHT must darken RGB while preserving alpha=255, got {p_menu:?}"
    );
    assert_eq!(p_backdrop[3], 0, "backdrop behind BG0 3D must set alpha=0");

    // Frame 1: DQ4 opaque black CLEAR_COLOR (alpha=31) with 0 tris -> MUST emit WGP1 so 3D clear
    // fills backdrop pixels (mask2d.a==0) while 2D menu (mask2d.a==255) stays visible on top!
    machine.bus_mut().gx3d.clear_color = 0x001F_0000;
    fb.begin_frame();
    gpu.clear();
    let stats_opaque = {
        let mut ctx = FrameContext::new(&input, &mut fb, &mut audio).with_gpu_commands(&mut gpu);
        machine.run_frame(&mut ctx).unwrap()
    };
    assert!(
        !gpu.is_empty() && stats_opaque.gpu_command_bytes > 12,
        "opaque clear_alpha=31 must still emit WGP1 clear pass"
    );
    let begin = gpu
        .iter()
        .find(|c| c.opcode == GpuCommandOpcode::BeginPass)
        .expect("missing BeginPass");
    assert_eq!(
        u32::from_le_bytes(begin.payload[0..4].try_into().unwrap()),
        1,
        "BeginPass must target Display 1 (Bottom Screen)"
    );

    // Frame 2: CLI software 3D path (`gpu_commands: None`) keeps alpha=255 on EVERY pixel!
    fb.begin_frame();
    {
        let mut ctx = FrameContext::new(&input, &mut fb, &mut audio);
        machine.run_frame(&mut ctx).unwrap();
    }
    let bot_cli = fb.presented_pixels(1).unwrap();
    assert!(
        bot_cli.chunks_exact(4).all(|px| px[3] == 255),
        "CLI software 3D path must keep alpha=255 everywhere"
    );
}

#[test]
fn regression_dispcapcnt_source_b_only_skips_software_3d() {
    let mut machine = NdsMachine::new();
    // Map Bank C and Bank D to LCDC; fill Bank C pixel (0,0) with magenta (`0xFC1F`)
    machine.bus_mut().vram.write_vramcnt(2, 0x80);
    machine.bus_mut().vram.write_vramcnt(3, 0x80);
    machine.bus_mut().vram.bank_slice_mut(2)[0..2].copy_from_slice(&0xFC1Fu16.to_le_bytes());

    // Configure Engine A Mode 2 reading Bank C + BG0_3D enabled + DISPCAPCNT capture_mode=1 (Source B only) -> Bank D!
    machine.bus_mut().ppu2d.engine_a.dispcnt = (2 << 18) | (2 << 16) | (1 << 8) | (1 << 3);
    machine.bus_mut().ppu2d.dispcapcnt = (1 << 31) | (1 << 29) | (3 << 20) | (3 << 16);
    // Set distinct GX3D clear color (opaque green); if render_software_3d were erroneously called,
    // sw_color_666a5 would be overwritten with green! Instead, leave a canary in software 3D via reset.
    machine.bus_mut().gx3d.clear_color = 0x001F_03E0; // opaque green

    let mut fb = OwnedFramebuffer::new_dual((256, 192), (256, 192));
    let mut audio = NullAudioSink::default();
    let mut gpu = GpuCommandBuffer::with_capacity(1024);
    let input = InputFrame::neutral();

    fb.begin_frame();
    gpu.clear();
    {
        let mut ctx = FrameContext::new(&input, &mut fb, &mut audio).with_gpu_commands(&mut gpu);
        machine.run_frame(&mut ctx).unwrap();
    }

    // Bank D must have captured Source B (Bank C magenta `0xFC1F`)
    let bank_d = machine.bus().vram.bank_slice(3);
    assert_eq!(u16::from_le_bytes([bank_d[0], bank_d[1]]), 0xFC1F);
    // And software 3D rasterizer must NOT have been invoked (sw_color_666a5 remains default [0,0,0,0] instead of green!)
    assert_eq!(
        machine.bus().gx3d.software_scanline(0).unwrap()[0],
        [0, 0, 0, 0]
    );
}
