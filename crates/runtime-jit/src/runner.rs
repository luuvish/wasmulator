// SPDX-License-Identifier: MIT
//! Host execution abstraction, zero-`unsafe` WebAssembly 1.0 MVP bytecode
//! runner ([`EmbeddedWasmRunner`]), and direct IR reference interpreter
//! ([`IrReferenceRunner`]).

use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;

use crate::ir::{
    JitContextLayout, JitIrBlock, JitOp, STORE_FLAG_BAILED_OUT, STORE_FLAG_WROTE_MEMORY,
};
use crate::validate::{validate_wasm_module, WasmValidateError};
use crate::wasm_emit::{validate_ir_block, CompiledWasmBlock, JitCompileError};
use crate::wasm_fmt::{op, valtype, Reader, WASM_MAGIC, WASM_VERSION};

/// Fast stack-allocated operand stack capacity for [`EmbeddedWasmRunner`].
const MAX_EXEC_STACK: usize = 128;

/// Fast stack-allocated control frame nesting limit for [`EmbeddedWasmRunner`].
const MAX_CTRL_DEPTH: usize = 64;

/// Fast stack-allocated local variable array size (covers all compiler-emitted blocks).
const INLINE_LOCALS: usize = 64;

/// Guest memory bus interface imported by compiled WebAssembly 1.0 block modules.
pub trait JitMemoryBus {
    /// Reads an 8-bit unsigned value from guest address `addr`.
    fn read8(&mut self, addr: u32) -> u8;
    /// Reads a 16-bit unsigned value from guest address `addr`.
    fn read16(&mut self, addr: u32) -> u16;
    /// Reads a 32-bit value from guest address `addr`.
    fn read32(&mut self, addr: u32) -> u32;
    /// Writes an 8-bit value to guest address `addr`.
    fn write8(&mut self, addr: u32, val: u8);
    /// Writes a 16-bit value to guest address `addr`.
    fn write16(&mut self, addr: u32, val: u16);
    /// Writes a 32-bit value to guest address `addr`.
    fn write32(&mut self, addr: u32, val: u32);
}

/// Execution result returned after running a compiled block or IR reference block.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct JitExecOutcome {
    /// Exact guest cycles executed during this invocation.
    pub cycles: u32,
    /// Guest PC written into `ctx[pc_off]` upon block exit (or bailout PC).
    pub next_pc: u32,
    /// `true` if execution terminated early via [`JitOp::Bailout`].
    pub bailed_out: bool,
    /// Guest-defined 32-bit bailout reason code (`0` if `bailed_out == false`).
    pub bailout_reason: u32,
    /// `true` if at least one guest memory write occurred during this invocation.
    pub wrote_memory: bool,
    /// Lowest inclusive guest byte address written (`0` if `wrote_memory == false`).
    pub write_min: u32,
    /// Highest inclusive guest byte address written (`0` if `wrote_memory == false`).
    pub write_max: u32,
}

/// Runtime trap raised by WebAssembly 1.0 bytecode execution.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum WasmTrap {
    Unreachable,
    IntegerDivideByZero,
    IntegerOverflow,
    MemoryOutOfBounds,
    StackOverflow,
    StackUnderflow,
    ControlOverflow,
    ControlUnderflow,
    InvalidOpcode(u8),
    InvalidLocal,
    InvalidCall,
    UnexpectedEof,
}

/// Errors returned by [`WasmBlockHost::instantiate`], [`WasmBlockHost::execute`],
/// or [`IrReferenceRunner::execute`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum JitExecError {
    InvalidModule(WasmValidateError),
    InvalidIr(JitCompileError),
    InvalidContextLayout,
    ContextBufferTooSmall { actual: usize, required: usize },
    UnsupportedImport,
    MissingExport,
    Trap(WasmTrap),
}

/// Static-dispatch WebAssembly host interface shared across browser
/// `WebAssembly.Module` hosts and native/CLI runners.
pub trait WasmBlockHost {
    /// Instantiated compiled block handle stored in cache slots.
    type Instance: Clone;

    /// Validates and instantiates a compiled WebAssembly 1.0 block module.
    fn instantiate(&mut self, block: &CompiledWasmBlock) -> Result<Self::Instance, JitExecError>;

    /// Executes an instantiated block against linear guest context `ctx` and `bus`.
    fn execute<B: JitMemoryBus>(
        &mut self,
        instance: &Self::Instance,
        ctx: &mut [u8],
        layout: &JitContextLayout,
        bus: &mut B,
        max_cycles: u32,
    ) -> Result<JitExecOutcome, JitExecError>;
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum ImportFnKind {
    Read8,
    Read16,
    Read32,
    Write8,
    Write16,
    Write32,
}

/// Validated, pre-parsed WebAssembly 1.0 block instance for [`EmbeddedWasmRunner`].
#[derive(Clone, Debug)]
pub struct CompiledWasmInstance {
    wasm_bytes: Box<[u8]>,
    block_page: u32,
    code_start: usize,
    code_end: usize,
    num_locals: usize,
    imports: Box<[ImportFnKind]>,
}

impl CompiledWasmInstance {
    /// Returns the raw WebAssembly 1.0 binary bytes (`\0asm\x01\0\0\0...`).
    #[inline]
    pub fn wasm_bytes(&self) -> &[u8] {
        &self.wasm_bytes
    }

    /// Returns the 4 KiB SMC page base address associated with this instance.
    #[inline]
    pub const fn block_page(&self) -> u32 {
        self.block_page
    }
}

/// Clean-room, zero-`unsafe` WebAssembly 1.0 MVP bytecode interpreter.
///
/// Validates every emitted `.wasm` module on [`WasmBlockHost::instantiate`] and
/// directly decodes and executes its WebAssembly 1.0 bytecode against `ctx` and
/// [`JitMemoryBus`] with zero heap allocations in the hot execution path.
#[derive(Clone, Debug, Default)]
pub struct EmbeddedWasmRunner {
    instantiated_count: u64,
    executed_count: u64,
}

impl EmbeddedWasmRunner {
    /// Creates a new [`EmbeddedWasmRunner`].
    #[inline]
    pub const fn new() -> Self {
        Self {
            instantiated_count: 0,
            executed_count: 0,
        }
    }

    /// Total WebAssembly 1.0 modules instantiated by this runner.
    #[inline]
    pub const fn instantiated_count(&self) -> u64 {
        self.instantiated_count
    }

    /// Total block invocations executed by this runner.
    #[inline]
    pub const fn executed_count(&self) -> u64 {
        self.executed_count
    }
}

impl WasmBlockHost for EmbeddedWasmRunner {
    type Instance = CompiledWasmInstance;

    fn instantiate(&mut self, block: &CompiledWasmBlock) -> Result<Self::Instance, JitExecError> {
        let bytes = &block.wasm_bytes;
        validate_wasm_module(bytes).map_err(JitExecError::InvalidModule)?;

        let parsed = parse_module_for_exec(bytes)?;
        self.instantiated_count = self.instantiated_count.wrapping_add(1);

        Ok(CompiledWasmInstance {
            wasm_bytes: bytes.to_vec().into_boxed_slice(),
            block_page: block.block_page,
            code_start: parsed.code_start,
            code_end: parsed.code_end,
            num_locals: parsed.num_locals,
            imports: parsed.imports.into_boxed_slice(),
        })
    }

    fn execute<B: JitMemoryBus>(
        &mut self,
        instance: &Self::Instance,
        ctx: &mut [u8],
        layout: &JitContextLayout,
        bus: &mut B,
        max_cycles: u32,
    ) -> Result<JitExecOutcome, JitExecError> {
        if !layout.is_valid() {
            return Err(JitExecError::InvalidContextLayout);
        }
        if ctx.len() < layout.ctx_size {
            return Err(JitExecError::ContextBufferTooSmall {
                actual: ctx.len(),
                required: layout.ctx_size,
            });
        }

        // Prepare ABI scratch fields inside `ctx`.
        write_le_u32(ctx, layout.store_flag_off, 0);
        write_le_u32(ctx, layout.store_min_off, 0);
        write_le_u32(ctx, layout.store_max_off, 0);
        write_le_u32(ctx, layout.block_page_off, instance.block_page);

        let code = &instance.wasm_bytes[instance.code_start..instance.code_end];
        let cycles = if instance.num_locals <= INLINE_LOCALS {
            let mut locals = [0u64; INLINE_LOCALS];
            locals[0] = 0; // ctx linear memory pointer = 0
            locals[1] = u64::from(max_cycles);
            execute_wasm_bytecode(
                code,
                &mut locals[..instance.num_locals],
                &instance.imports,
                ctx,
                bus,
            )?
        } else {
            let mut locals = vec![0u64; instance.num_locals];
            locals[0] = 0;
            locals[1] = u64::from(max_cycles);
            execute_wasm_bytecode(code, &mut locals, &instance.imports, ctx, bus)?
        };

        self.executed_count = self.executed_count.wrapping_add(1);
        Ok(unpack_outcome(ctx, layout, cycles))
    }
}

struct ParsedExecModule {
    code_start: usize,
    code_end: usize,
    num_locals: usize,
    imports: Vec<ImportFnKind>,
}

fn parse_module_for_exec(bytes: &[u8]) -> Result<ParsedExecModule, JitExecError> {
    let mut r = Reader::new(bytes);
    if r.read_bytes(4).map_err(JitExecError::InvalidModule)? != WASM_MAGIC {
        return Err(JitExecError::InvalidModule(WasmValidateError::InvalidMagic));
    }
    if r.read_bytes(4).map_err(JitExecError::InvalidModule)? != WASM_VERSION {
        return Err(JitExecError::InvalidModule(
            WasmValidateError::InvalidVersion,
        ));
    }

    let mut type_param_counts: Vec<usize> = Vec::new();
    let mut func_type_indices: Vec<usize> = Vec::new();
    let mut imports: Vec<ImportFnKind> = Vec::new();
    let mut exec_func_idx: Option<usize> = None;
    let mut code_bodies: Vec<(usize, usize)> = Vec::new();

    while r.remaining() > 0 {
        let sec_id = r.read_u8().map_err(JitExecError::InvalidModule)?;
        let sec_len = r.read_u32_leb().map_err(JitExecError::InvalidModule)? as usize;
        let sec_start = r.pos;
        let sec_bytes = r.read_bytes(sec_len).map_err(JitExecError::InvalidModule)?;
        let mut sr = Reader::new(sec_bytes);

        match sec_id {
            1 => {
                let count = sr.read_u32_leb().map_err(JitExecError::InvalidModule)? as usize;
                for _ in 0..count {
                    let _ = sr.read_u8().map_err(JitExecError::InvalidModule)?;
                    let np = sr.read_u32_leb().map_err(JitExecError::InvalidModule)? as usize;
                    let _ = sr.read_bytes(np).map_err(JitExecError::InvalidModule)?;
                    let nr = sr.read_u32_leb().map_err(JitExecError::InvalidModule)? as usize;
                    let _ = sr.read_bytes(nr).map_err(JitExecError::InvalidModule)?;
                    type_param_counts.push(np);
                }
            }
            2 => {
                let count = sr.read_u32_leb().map_err(JitExecError::InvalidModule)? as usize;
                for _ in 0..count {
                    let module = sr.read_str().map_err(JitExecError::InvalidModule)?;
                    let field = sr.read_str().map_err(JitExecError::InvalidModule)?;
                    let kind = sr.read_u8().map_err(JitExecError::InvalidModule)?;
                    match kind {
                        0x00 => {
                            let ty_idx =
                                sr.read_u32_leb().map_err(JitExecError::InvalidModule)? as usize;
                            func_type_indices.push(ty_idx);
                            if module != "env" {
                                return Err(JitExecError::UnsupportedImport);
                            }
                            let fn_kind = match field {
                                "read8" => ImportFnKind::Read8,
                                "read16" => ImportFnKind::Read16,
                                "read32" => ImportFnKind::Read32,
                                "write8" => ImportFnKind::Write8,
                                "write16" => ImportFnKind::Write16,
                                "write32" => ImportFnKind::Write32,
                                _ => return Err(JitExecError::UnsupportedImport),
                            };
                            imports.push(fn_kind);
                        }
                        0x02 => {
                            if module != "env" || field != "memory" {
                                return Err(JitExecError::UnsupportedImport);
                            }
                            let flags = sr.read_u8().map_err(JitExecError::InvalidModule)?;
                            let _min = sr.read_u32_leb().map_err(JitExecError::InvalidModule)?;
                            if flags == 0x01 {
                                let _max =
                                    sr.read_u32_leb().map_err(JitExecError::InvalidModule)?;
                            }
                        }
                        _ => return Err(JitExecError::UnsupportedImport),
                    }
                }
            }
            3 => {
                let count = sr.read_u32_leb().map_err(JitExecError::InvalidModule)? as usize;
                for _ in 0..count {
                    let ty_idx = sr.read_u32_leb().map_err(JitExecError::InvalidModule)? as usize;
                    func_type_indices.push(ty_idx);
                }
            }
            7 => {
                let count = sr.read_u32_leb().map_err(JitExecError::InvalidModule)? as usize;
                for _ in 0..count {
                    let name = sr.read_str().map_err(JitExecError::InvalidModule)?;
                    let kind = sr.read_u8().map_err(JitExecError::InvalidModule)?;
                    let idx = sr.read_u32_leb().map_err(JitExecError::InvalidModule)? as usize;
                    if kind == 0x00 && name == "exec_block" {
                        exec_func_idx = Some(idx);
                    }
                }
            }
            10 => {
                let count = sr.read_u32_leb().map_err(JitExecError::InvalidModule)? as usize;
                for _ in 0..count {
                    let body_len = sr.read_u32_leb().map_err(JitExecError::InvalidModule)? as usize;
                    let body_start = sec_start + sr.pos;
                    let _ = sr
                        .read_bytes(body_len)
                        .map_err(JitExecError::InvalidModule)?;
                    code_bodies.push((body_start, body_start + body_len));
                }
            }
            _ => {}
        }
    }

    let exec_idx = exec_func_idx.ok_or(JitExecError::MissingExport)?;
    let defined_idx = exec_idx
        .checked_sub(imports.len())
        .ok_or(JitExecError::MissingExport)?;
    let &(body_start, body_end) = code_bodies
        .get(defined_idx)
        .ok_or(JitExecError::MissingExport)?;
    let ty_idx = *func_type_indices
        .get(exec_idx)
        .ok_or(JitExecError::MissingExport)?;
    let param_count = *type_param_counts
        .get(ty_idx)
        .ok_or(JitExecError::MissingExport)?;
    if param_count < 2 {
        return Err(JitExecError::MissingExport);
    }

    // Parse local declarations at the start of the function body.
    let mut br = Reader::new(&bytes[body_start..body_end]);
    let groups = br.read_u32_leb().map_err(JitExecError::InvalidModule)? as usize;
    let mut num_locals = param_count;
    for _ in 0..groups {
        let count = br.read_u32_leb().map_err(JitExecError::InvalidModule)? as usize;
        let _vt = br.read_u8().map_err(JitExecError::InvalidModule)?;
        num_locals = num_locals.saturating_add(count);
    }

    Ok(ParsedExecModule {
        code_start: body_start + br.pos,
        code_end: body_end,
        num_locals,
        imports,
    })
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum ExecBlockKind {
    Function,
    Block,
    Loop,
    If,
}

#[derive(Copy, Clone, Debug)]
struct ExecFrame {
    kind: ExecBlockKind,
    arity: usize,
    stack_height: usize,
    loop_pc: usize,
}

fn execute_wasm_bytecode<B: JitMemoryBus>(
    code: &[u8],
    locals: &mut [u64],
    imports: &[ImportFnKind],
    mem: &mut [u8],
    bus: &mut B,
) -> Result<u32, JitExecError> {
    let mut stack = [0u64; MAX_EXEC_STACK];
    let mut sp = 0usize;

    let mut ctrl = [ExecFrame {
        kind: ExecBlockKind::Function,
        arity: 1,
        stack_height: 0,
        loop_pc: 0,
    }; MAX_CTRL_DEPTH];
    let mut cp = 1usize; // Function frame is at index 0.

    let mut r = Reader::new(code);

    macro_rules! push {
        ($v:expr) => {{
            if sp >= MAX_EXEC_STACK {
                return Err(JitExecError::Trap(WasmTrap::StackOverflow));
            }
            stack[sp] = $v;
            sp += 1;
        }};
    }

    macro_rules! pop {
        () => {{
            if sp == 0 {
                return Err(JitExecError::Trap(WasmTrap::StackUnderflow));
            }
            sp -= 1;
            stack[sp]
        }};
    }

    while r.remaining() > 0 {
        let opc = r
            .read_u8()
            .map_err(|_| JitExecError::Trap(WasmTrap::UnexpectedEof))?;
        match opc {
            op::UNREACHABLE => return Err(JitExecError::Trap(WasmTrap::Unreachable)),
            op::NOP => {}
            op::BLOCK => {
                let bt = r
                    .read_u8()
                    .map_err(|_| JitExecError::Trap(WasmTrap::UnexpectedEof))?;
                if cp >= MAX_CTRL_DEPTH {
                    return Err(JitExecError::Trap(WasmTrap::ControlOverflow));
                }
                ctrl[cp] = ExecFrame {
                    kind: ExecBlockKind::Block,
                    arity: usize::from(bt != valtype::EMPTY),
                    stack_height: sp,
                    loop_pc: 0,
                };
                cp += 1;
            }
            op::LOOP => {
                let _bt = r
                    .read_u8()
                    .map_err(|_| JitExecError::Trap(WasmTrap::UnexpectedEof))?;
                if cp >= MAX_CTRL_DEPTH {
                    return Err(JitExecError::Trap(WasmTrap::ControlOverflow));
                }
                ctrl[cp] = ExecFrame {
                    kind: ExecBlockKind::Loop,
                    arity: 0,
                    stack_height: sp,
                    loop_pc: r.pos,
                };
                cp += 1;
            }
            op::IF => {
                let bt = r
                    .read_u8()
                    .map_err(|_| JitExecError::Trap(WasmTrap::UnexpectedEof))?;
                let cond = pop!() as u32;
                if cp >= MAX_CTRL_DEPTH {
                    return Err(JitExecError::Trap(WasmTrap::ControlOverflow));
                }
                ctrl[cp] = ExecFrame {
                    kind: ExecBlockKind::If,
                    arity: usize::from(bt != valtype::EMPTY),
                    stack_height: sp,
                    loop_pc: 0,
                };
                cp += 1;
                if cond == 0 {
                    let hit_else = skip_to_else_or_end(&mut r)?;
                    if !hit_else {
                        cp -= 1;
                    }
                }
            }
            op::ELSE => {
                skip_to_end(&mut r, 0)?;
                if cp == 0 {
                    return Err(JitExecError::Trap(WasmTrap::ControlUnderflow));
                }
                cp -= 1;
            }
            op::END => {
                if cp == 0 {
                    return Err(JitExecError::Trap(WasmTrap::ControlUnderflow));
                }
                cp -= 1;
                if cp == 0 {
                    return Ok(pop!() as u32);
                }
            }
            op::BR => {
                let target = r
                    .read_u32_leb()
                    .map_err(|_| JitExecError::Trap(WasmTrap::UnexpectedEof))?
                    as usize;
                if let Some(ret) =
                    execute_branch(&mut r, &mut stack, &mut sp, &ctrl, &mut cp, target)?
                {
                    return Ok(ret);
                }
            }
            op::BR_IF => {
                let target = r
                    .read_u32_leb()
                    .map_err(|_| JitExecError::Trap(WasmTrap::UnexpectedEof))?
                    as usize;
                let cond = pop!() as u32;
                if cond != 0 {
                    if let Some(ret) =
                        execute_branch(&mut r, &mut stack, &mut sp, &ctrl, &mut cp, target)?
                    {
                        return Ok(ret);
                    }
                }
            }
            op::BR_TABLE => {
                let count = r
                    .read_u32_leb()
                    .map_err(|_| JitExecError::Trap(WasmTrap::UnexpectedEof))?
                    as usize;
                let idx = pop!() as u32 as usize;
                let mut chosen = 0usize;
                for i in 0..count {
                    let t = r
                        .read_u32_leb()
                        .map_err(|_| JitExecError::Trap(WasmTrap::UnexpectedEof))?
                        as usize;
                    if i == idx {
                        chosen = t;
                    }
                }
                let default_t = r
                    .read_u32_leb()
                    .map_err(|_| JitExecError::Trap(WasmTrap::UnexpectedEof))?
                    as usize;
                if idx >= count {
                    chosen = default_t;
                }
                if let Some(ret) =
                    execute_branch(&mut r, &mut stack, &mut sp, &ctrl, &mut cp, chosen)?
                {
                    return Ok(ret);
                }
            }
            op::RETURN => {
                return Ok(pop!() as u32);
            }
            op::CALL => {
                let fidx = r
                    .read_u32_leb()
                    .map_err(|_| JitExecError::Trap(WasmTrap::UnexpectedEof))?
                    as usize;
                let kind = *imports
                    .get(fidx)
                    .ok_or(JitExecError::Trap(WasmTrap::InvalidCall))?;
                match kind {
                    ImportFnKind::Read8 => {
                        let addr = pop!() as u32;
                        push!(u64::from(bus.read8(addr)));
                    }
                    ImportFnKind::Read16 => {
                        let addr = pop!() as u32;
                        push!(u64::from(bus.read16(addr)));
                    }
                    ImportFnKind::Read32 => {
                        let addr = pop!() as u32;
                        push!(u64::from(bus.read32(addr)));
                    }
                    ImportFnKind::Write8 => {
                        let val = pop!() as u8;
                        let addr = pop!() as u32;
                        bus.write8(addr, val);
                    }
                    ImportFnKind::Write16 => {
                        let val = pop!() as u16;
                        let addr = pop!() as u32;
                        bus.write16(addr, val);
                    }
                    ImportFnKind::Write32 => {
                        let val = pop!() as u32;
                        let addr = pop!() as u32;
                        bus.write32(addr, val);
                    }
                }
            }
            op::DROP => {
                let _ = pop!();
            }
            op::SELECT => {
                let cond = pop!() as u32;
                let v2 = pop!();
                let v1 = pop!();
                push!(if cond != 0 { v1 } else { v2 });
            }
            op::LOCAL_GET => {
                let idx = r
                    .read_u32_leb()
                    .map_err(|_| JitExecError::Trap(WasmTrap::UnexpectedEof))?
                    as usize;
                let val = *locals
                    .get(idx)
                    .ok_or(JitExecError::Trap(WasmTrap::InvalidLocal))?;
                push!(val);
            }
            op::LOCAL_SET => {
                let idx = r
                    .read_u32_leb()
                    .map_err(|_| JitExecError::Trap(WasmTrap::UnexpectedEof))?
                    as usize;
                let val = pop!();
                let slot = locals
                    .get_mut(idx)
                    .ok_or(JitExecError::Trap(WasmTrap::InvalidLocal))?;
                *slot = val;
            }
            op::LOCAL_TEE => {
                let idx = r
                    .read_u32_leb()
                    .map_err(|_| JitExecError::Trap(WasmTrap::UnexpectedEof))?
                    as usize;
                if sp == 0 {
                    return Err(JitExecError::Trap(WasmTrap::StackUnderflow));
                }
                let val = stack[sp - 1];
                let slot = locals
                    .get_mut(idx)
                    .ok_or(JitExecError::Trap(WasmTrap::InvalidLocal))?;
                *slot = val;
            }

            // ---- Memory Loads ----
            op::I32_LOAD8_U => {
                let ea = read_effective_addr(&mut r, pop!() as u32, 1, mem.len())?;
                push!(u64::from(mem[ea]));
            }
            op::I32_LOAD8_S => {
                let ea = read_effective_addr(&mut r, pop!() as u32, 1, mem.len())?;
                push!(u64::from((mem[ea] as i8 as i32) as u32));
            }
            op::I32_LOAD16_U => {
                let ea = read_effective_addr(&mut r, pop!() as u32, 2, mem.len())?;
                let v = u16::from_le_bytes([mem[ea], mem[ea + 1]]);
                push!(u64::from(v));
            }
            op::I32_LOAD16_S => {
                let ea = read_effective_addr(&mut r, pop!() as u32, 2, mem.len())?;
                let v = i16::from_le_bytes([mem[ea], mem[ea + 1]]) as i32 as u32;
                push!(u64::from(v));
            }
            op::I32_LOAD => {
                let ea = read_effective_addr(&mut r, pop!() as u32, 4, mem.len())?;
                let v = u32::from_le_bytes([mem[ea], mem[ea + 1], mem[ea + 2], mem[ea + 3]]);
                push!(u64::from(v));
            }
            op::I64_LOAD8_U => {
                let ea = read_effective_addr(&mut r, pop!() as u32, 1, mem.len())?;
                push!(u64::from(mem[ea]));
            }
            op::I64_LOAD8_S => {
                let ea = read_effective_addr(&mut r, pop!() as u32, 1, mem.len())?;
                push!((mem[ea] as i8 as i64) as u64);
            }
            op::I64_LOAD16_U => {
                let ea = read_effective_addr(&mut r, pop!() as u32, 2, mem.len())?;
                let v = u16::from_le_bytes([mem[ea], mem[ea + 1]]);
                push!(u64::from(v));
            }
            op::I64_LOAD16_S => {
                let ea = read_effective_addr(&mut r, pop!() as u32, 2, mem.len())?;
                let v = i16::from_le_bytes([mem[ea], mem[ea + 1]]) as i64 as u64;
                push!(v);
            }
            op::I64_LOAD32_U => {
                let ea = read_effective_addr(&mut r, pop!() as u32, 4, mem.len())?;
                let v = u32::from_le_bytes([mem[ea], mem[ea + 1], mem[ea + 2], mem[ea + 3]]);
                push!(u64::from(v));
            }
            op::I64_LOAD32_S => {
                let ea = read_effective_addr(&mut r, pop!() as u32, 4, mem.len())?;
                let v = i32::from_le_bytes([mem[ea], mem[ea + 1], mem[ea + 2], mem[ea + 3]]) as i64
                    as u64;
                push!(v);
            }
            op::I64_LOAD => {
                let ea = read_effective_addr(&mut r, pop!() as u32, 8, mem.len())?;
                let v = u64::from_le_bytes([
                    mem[ea],
                    mem[ea + 1],
                    mem[ea + 2],
                    mem[ea + 3],
                    mem[ea + 4],
                    mem[ea + 5],
                    mem[ea + 6],
                    mem[ea + 7],
                ]);
                push!(v);
            }

            // ---- Memory Stores ----
            op::I32_STORE8 | op::I64_STORE8 => {
                let val = pop!() as u8;
                let base = pop!() as u32;
                let ea = read_effective_addr(&mut r, base, 1, mem.len())?;
                mem[ea] = val;
            }
            op::I32_STORE16 | op::I64_STORE16 => {
                let val = pop!() as u16;
                let base = pop!() as u32;
                let ea = read_effective_addr(&mut r, base, 2, mem.len())?;
                mem[ea..ea + 2].copy_from_slice(&val.to_le_bytes());
            }
            op::I32_STORE | op::I64_STORE32 => {
                let val = pop!() as u32;
                let base = pop!() as u32;
                let ea = read_effective_addr(&mut r, base, 4, mem.len())?;
                mem[ea..ea + 4].copy_from_slice(&val.to_le_bytes());
            }
            op::I64_STORE => {
                let val = pop!();
                let base = pop!() as u32;
                let ea = read_effective_addr(&mut r, base, 8, mem.len())?;
                mem[ea..ea + 8].copy_from_slice(&val.to_le_bytes());
            }

            // ---- Constants ----
            op::I32_CONST => {
                let v = r
                    .read_i32_leb()
                    .map_err(|_| JitExecError::Trap(WasmTrap::UnexpectedEof))?
                    as u32;
                push!(u64::from(v));
            }
            op::I64_CONST => {
                let v = r
                    .read_i64_leb()
                    .map_err(|_| JitExecError::Trap(WasmTrap::UnexpectedEof))?
                    as u64;
                push!(v);
            }

            // ---- i32 Unary ----
            op::I32_EQZ => {
                let a = pop!() as u32;
                push!(u64::from(a == 0));
            }
            op::I32_CLZ => {
                let a = pop!() as u32;
                push!(u64::from(a.leading_zeros()));
            }
            op::I32_CTZ => {
                let a = pop!() as u32;
                push!(u64::from(a.trailing_zeros()));
            }
            op::I32_POPCNT => {
                let a = pop!() as u32;
                push!(u64::from(a.count_ones()));
            }

            // ---- i32 Binary & Compare ----
            op::I32_EQ => {
                let b = pop!() as u32;
                let a = pop!() as u32;
                push!(u64::from(a == b));
            }
            op::I32_NE => {
                let b = pop!() as u32;
                let a = pop!() as u32;
                push!(u64::from(a != b));
            }
            op::I32_LT_S => {
                let b = pop!() as u32 as i32;
                let a = pop!() as u32 as i32;
                push!(u64::from(a < b));
            }
            op::I32_LT_U => {
                let b = pop!() as u32;
                let a = pop!() as u32;
                push!(u64::from(a < b));
            }
            op::I32_GT_S => {
                let b = pop!() as u32 as i32;
                let a = pop!() as u32 as i32;
                push!(u64::from(a > b));
            }
            op::I32_GT_U => {
                let b = pop!() as u32;
                let a = pop!() as u32;
                push!(u64::from(a > b));
            }
            op::I32_LE_S => {
                let b = pop!() as u32 as i32;
                let a = pop!() as u32 as i32;
                push!(u64::from(a <= b));
            }
            op::I32_LE_U => {
                let b = pop!() as u32;
                let a = pop!() as u32;
                push!(u64::from(a <= b));
            }
            op::I32_GE_S => {
                let b = pop!() as u32 as i32;
                let a = pop!() as u32 as i32;
                push!(u64::from(a >= b));
            }
            op::I32_GE_U => {
                let b = pop!() as u32;
                let a = pop!() as u32;
                push!(u64::from(a >= b));
            }
            op::I32_ADD => {
                let b = pop!() as u32;
                let a = pop!() as u32;
                push!(u64::from(a.wrapping_add(b)));
            }
            op::I32_SUB => {
                let b = pop!() as u32;
                let a = pop!() as u32;
                push!(u64::from(a.wrapping_sub(b)));
            }
            op::I32_MUL => {
                let b = pop!() as u32;
                let a = pop!() as u32;
                push!(u64::from(a.wrapping_mul(b)));
            }
            op::I32_DIV_S => {
                let b = pop!() as u32 as i32;
                let a = pop!() as u32 as i32;
                if b == 0 {
                    return Err(JitExecError::Trap(WasmTrap::IntegerDivideByZero));
                }
                if a == i32::MIN && b == -1 {
                    return Err(JitExecError::Trap(WasmTrap::IntegerOverflow));
                }
                push!(u64::from(a.wrapping_div(b) as u32));
            }
            op::I32_DIV_U => {
                let b = pop!() as u32;
                let a = pop!() as u32;
                if b == 0 {
                    return Err(JitExecError::Trap(WasmTrap::IntegerDivideByZero));
                }
                push!(u64::from(a / b));
            }
            op::I32_REM_S => {
                let b = pop!() as u32 as i32;
                let a = pop!() as u32 as i32;
                if b == 0 {
                    return Err(JitExecError::Trap(WasmTrap::IntegerDivideByZero));
                }
                push!(u64::from(a.wrapping_rem(b) as u32));
            }
            op::I32_REM_U => {
                let b = pop!() as u32;
                let a = pop!() as u32;
                if b == 0 {
                    return Err(JitExecError::Trap(WasmTrap::IntegerDivideByZero));
                }
                push!(u64::from(a % b));
            }
            op::I32_AND => {
                let b = pop!() as u32;
                let a = pop!() as u32;
                push!(u64::from(a & b));
            }
            op::I32_OR => {
                let b = pop!() as u32;
                let a = pop!() as u32;
                push!(u64::from(a | b));
            }
            op::I32_XOR => {
                let b = pop!() as u32;
                let a = pop!() as u32;
                push!(u64::from(a ^ b));
            }
            op::I32_SHL => {
                let b = pop!() as u32;
                let a = pop!() as u32;
                push!(u64::from(a.wrapping_shl(b & 31)));
            }
            op::I32_SHR_S => {
                let b = pop!() as u32;
                let a = pop!() as u32 as i32;
                push!(u64::from(a.wrapping_shr(b & 31) as u32));
            }
            op::I32_SHR_U => {
                let b = pop!() as u32;
                let a = pop!() as u32;
                push!(u64::from(a.wrapping_shr(b & 31)));
            }
            op::I32_ROTL => {
                let b = pop!() as u32;
                let a = pop!() as u32;
                push!(u64::from(a.rotate_left(b & 31)));
            }
            op::I32_ROTR => {
                let b = pop!() as u32;
                let a = pop!() as u32;
                push!(u64::from(a.rotate_right(b & 31)));
            }

            // ---- i64 Comparisons ----
            op::I64_EQZ => {
                let a = pop!();
                push!(u64::from(a == 0));
            }
            op::I64_EQ => {
                let b = pop!();
                let a = pop!();
                push!(u64::from(a == b));
            }
            op::I64_NE => {
                let b = pop!();
                let a = pop!();
                push!(u64::from(a != b));
            }
            op::I64_LT_S => {
                let b = pop!() as i64;
                let a = pop!() as i64;
                push!(u64::from(a < b));
            }
            op::I64_LT_U => {
                let b = pop!();
                let a = pop!();
                push!(u64::from(a < b));
            }
            op::I64_GT_S => {
                let b = pop!() as i64;
                let a = pop!() as i64;
                push!(u64::from(a > b));
            }
            op::I64_GT_U => {
                let b = pop!();
                let a = pop!();
                push!(u64::from(a > b));
            }
            op::I64_LE_S => {
                let b = pop!() as i64;
                let a = pop!() as i64;
                push!(u64::from(a <= b));
            }
            op::I64_LE_U => {
                let b = pop!();
                let a = pop!();
                push!(u64::from(a <= b));
            }
            op::I64_GE_S => {
                let b = pop!() as i64;
                let a = pop!() as i64;
                push!(u64::from(a >= b));
            }
            op::I64_GE_U => {
                let b = pop!();
                let a = pop!();
                push!(u64::from(a >= b));
            }

            // ---- i64 Unary & Binary ----
            op::I64_CLZ => {
                let a = pop!();
                push!(u64::from(a.leading_zeros()));
            }
            op::I64_CTZ => {
                let a = pop!();
                push!(u64::from(a.trailing_zeros()));
            }
            op::I64_POPCNT => {
                let a = pop!();
                push!(u64::from(a.count_ones()));
            }
            op::I64_ADD => {
                let b = pop!();
                let a = pop!();
                push!(a.wrapping_add(b));
            }
            op::I64_SUB => {
                let b = pop!();
                let a = pop!();
                push!(a.wrapping_sub(b));
            }
            op::I64_MUL => {
                let b = pop!();
                let a = pop!();
                push!(a.wrapping_mul(b));
            }
            op::I64_DIV_S => {
                let b = pop!() as i64;
                let a = pop!() as i64;
                if b == 0 {
                    return Err(JitExecError::Trap(WasmTrap::IntegerDivideByZero));
                }
                if a == i64::MIN && b == -1 {
                    return Err(JitExecError::Trap(WasmTrap::IntegerOverflow));
                }
                push!(a.wrapping_div(b) as u64);
            }
            op::I64_DIV_U => {
                let b = pop!();
                let a = pop!();
                if b == 0 {
                    return Err(JitExecError::Trap(WasmTrap::IntegerDivideByZero));
                }
                push!(a / b);
            }
            op::I64_REM_S => {
                let b = pop!() as i64;
                let a = pop!() as i64;
                if b == 0 {
                    return Err(JitExecError::Trap(WasmTrap::IntegerDivideByZero));
                }
                push!(a.wrapping_rem(b) as u64);
            }
            op::I64_REM_U => {
                let b = pop!();
                let a = pop!();
                if b == 0 {
                    return Err(JitExecError::Trap(WasmTrap::IntegerDivideByZero));
                }
                push!(a % b);
            }
            op::I64_AND => {
                let b = pop!();
                let a = pop!();
                push!(a & b);
            }
            op::I64_OR => {
                let b = pop!();
                let a = pop!();
                push!(a | b);
            }
            op::I64_XOR => {
                let b = pop!();
                let a = pop!();
                push!(a ^ b);
            }
            op::I64_SHL => {
                let b = pop!();
                let a = pop!();
                push!(a.wrapping_shl((b & 63) as u32));
            }
            op::I64_SHR_S => {
                let b = pop!();
                let a = pop!() as i64;
                push!(a.wrapping_shr((b & 63) as u32) as u64);
            }
            op::I64_SHR_U => {
                let b = pop!();
                let a = pop!();
                push!(a.wrapping_shr((b & 63) as u32));
            }
            op::I64_ROTL => {
                let b = pop!();
                let a = pop!();
                push!(a.rotate_left((b & 63) as u32));
            }
            op::I64_ROTR => {
                let b = pop!();
                let a = pop!();
                push!(a.rotate_right((b & 63) as u32));
            }

            // ---- Conversions ----
            op::I32_WRAP_I64 => {
                let a = pop!();
                push!(u64::from(a as u32));
            }
            op::I64_EXTEND_I32_S => {
                let a = pop!() as u32 as i32;
                push!((a as i64) as u64);
            }
            op::I64_EXTEND_I32_U => {
                let a = pop!() as u32;
                push!(u64::from(a));
            }

            other => return Err(JitExecError::Trap(WasmTrap::InvalidOpcode(other))),
        }
    }

    Err(JitExecError::Trap(WasmTrap::UnexpectedEof))
}

fn execute_branch(
    r: &mut Reader<'_>,
    stack: &mut [u64; MAX_EXEC_STACK],
    sp: &mut usize,
    ctrl: &[ExecFrame; MAX_CTRL_DEPTH],
    cp: &mut usize,
    target_depth: usize,
) -> Result<Option<u32>, JitExecError> {
    if target_depth >= *cp {
        return Err(JitExecError::Trap(WasmTrap::ControlUnderflow));
    }
    let target_idx = *cp - 1 - target_depth;
    let frame = ctrl[target_idx];

    if frame.arity > 0 {
        if *sp == 0 {
            return Err(JitExecError::Trap(WasmTrap::StackUnderflow));
        }
        let val = stack[*sp - 1];
        *sp = frame.stack_height;
        stack[*sp] = val;
        *sp += 1;
    } else {
        *sp = frame.stack_height;
    }

    match frame.kind {
        ExecBlockKind::Function => {
            if *sp == 0 {
                return Err(JitExecError::Trap(WasmTrap::StackUnderflow));
            }
            *sp -= 1;
            Ok(Some(stack[*sp] as u32))
        }
        ExecBlockKind::Loop => {
            *cp = target_idx + 1;
            r.pos = frame.loop_pc;
            Ok(None)
        }
        ExecBlockKind::Block | ExecBlockKind::If => {
            *cp = target_idx;
            skip_to_end(r, target_depth)?;
            Ok(None)
        }
    }
}

#[inline]
fn read_effective_addr(
    r: &mut Reader<'_>,
    base: u32,
    width: usize,
    mem_len: usize,
) -> Result<usize, JitExecError> {
    let _align = r
        .read_u32_leb()
        .map_err(|_| JitExecError::Trap(WasmTrap::UnexpectedEof))?;
    let offset = r
        .read_u32_leb()
        .map_err(|_| JitExecError::Trap(WasmTrap::UnexpectedEof))?;
    let ea = u64::from(base) + u64::from(offset);
    let end = ea
        .checked_add(width as u64)
        .ok_or(JitExecError::Trap(WasmTrap::MemoryOutOfBounds))?;
    if end > mem_len as u64 {
        return Err(JitExecError::Trap(WasmTrap::MemoryOutOfBounds));
    }
    Ok(ea as usize)
}

fn skip_immediates(r: &mut Reader<'_>, opc: u8) -> Result<(), JitExecError> {
    match opc {
        op::BLOCK | op::LOOP | op::IF => {
            let _ = r
                .read_u8()
                .map_err(|_| JitExecError::Trap(WasmTrap::UnexpectedEof))?;
        }
        op::BR | op::BR_IF | op::CALL | op::LOCAL_GET | op::LOCAL_SET | op::LOCAL_TEE => {
            let _ = r
                .read_u32_leb()
                .map_err(|_| JitExecError::Trap(WasmTrap::UnexpectedEof))?;
        }
        op::BR_TABLE => {
            let n = r
                .read_u32_leb()
                .map_err(|_| JitExecError::Trap(WasmTrap::UnexpectedEof))?;
            for _ in 0..=n {
                let _ = r
                    .read_u32_leb()
                    .map_err(|_| JitExecError::Trap(WasmTrap::UnexpectedEof))?;
            }
        }
        op::I32_LOAD
        | op::I64_LOAD
        | op::I32_LOAD8_S
        | op::I32_LOAD8_U
        | op::I32_LOAD16_S
        | op::I32_LOAD16_U
        | op::I64_LOAD8_S
        | op::I64_LOAD8_U
        | op::I64_LOAD16_S
        | op::I64_LOAD16_U
        | op::I64_LOAD32_S
        | op::I64_LOAD32_U
        | op::I32_STORE
        | op::I64_STORE
        | op::I32_STORE8
        | op::I32_STORE16
        | op::I64_STORE8
        | op::I64_STORE16
        | op::I64_STORE32 => {
            let _ = r
                .read_u32_leb()
                .map_err(|_| JitExecError::Trap(WasmTrap::UnexpectedEof))?;
            let _ = r
                .read_u32_leb()
                .map_err(|_| JitExecError::Trap(WasmTrap::UnexpectedEof))?;
        }
        op::I32_CONST => {
            let _ = r
                .read_i32_leb()
                .map_err(|_| JitExecError::Trap(WasmTrap::UnexpectedEof))?;
        }
        op::I64_CONST => {
            let _ = r
                .read_i64_leb()
                .map_err(|_| JitExecError::Trap(WasmTrap::UnexpectedEof))?;
        }
        _ => {}
    }
    Ok(())
}

/// Skips forward from a false `IF` to either its matching `ELSE` (`Ok(true)`)
/// or its matching `END` (`Ok(false)`).
fn skip_to_else_or_end(r: &mut Reader<'_>) -> Result<bool, JitExecError> {
    let mut nest = 0usize;
    while r.remaining() > 0 {
        let opc = r
            .read_u8()
            .map_err(|_| JitExecError::Trap(WasmTrap::UnexpectedEof))?;
        match opc {
            op::BLOCK | op::LOOP | op::IF => {
                let _ = r
                    .read_u8()
                    .map_err(|_| JitExecError::Trap(WasmTrap::UnexpectedEof))?;
                nest += 1;
            }
            op::ELSE if nest == 0 => return Ok(true),
            op::END => {
                if nest == 0 {
                    return Ok(false);
                }
                nest -= 1;
            }
            _ => skip_immediates(r, opc)?,
        }
    }
    Err(JitExecError::Trap(WasmTrap::UnexpectedEof))
}

/// Skips forward past `target_depth + 1` enclosing `END` instructions.
fn skip_to_end(r: &mut Reader<'_>, target_depth: usize) -> Result<(), JitExecError> {
    let mut remaining_ends = target_depth + 1;
    while r.remaining() > 0 {
        let opc = r
            .read_u8()
            .map_err(|_| JitExecError::Trap(WasmTrap::UnexpectedEof))?;
        match opc {
            op::BLOCK | op::LOOP | op::IF => {
                let _ = r
                    .read_u8()
                    .map_err(|_| JitExecError::Trap(WasmTrap::UnexpectedEof))?;
                remaining_ends += 1;
            }
            op::END => {
                remaining_ends -= 1;
                if remaining_ends == 0 {
                    return Ok(());
                }
            }
            _ => skip_immediates(r, opc)?,
        }
    }
    Err(JitExecError::Trap(WasmTrap::UnexpectedEof))
}

// ============================================================================
// Direct IR Reference Interpreter (Differential Oracle)
// ============================================================================

/// Direct [`JitIrBlock`] reference interpreter used to verify 100% bit-exact
/// parity against compiled WebAssembly 1.0 execution.
#[derive(Copy, Clone, Debug, Default)]
pub struct IrReferenceRunner;

impl IrReferenceRunner {
    /// Directly executes `block` against `ctx`, `layout`, and `bus`.
    pub fn execute<B: JitMemoryBus>(
        block: &JitIrBlock,
        ctx: &mut [u8],
        layout: &JitContextLayout,
        bus: &mut B,
        max_cycles: u32,
    ) -> Result<JitExecOutcome, JitExecError> {
        if !layout.is_valid() {
            return Err(JitExecError::InvalidContextLayout);
        }
        if ctx.len() < layout.ctx_size {
            return Err(JitExecError::ContextBufferTooSmall {
                actual: ctx.len(),
                required: layout.ctx_size,
            });
        }
        validate_ir_block(block, layout).map_err(JitExecError::InvalidIr)?;

        // Match the exact ABI prologue performed by `EmbeddedWasmRunner`.
        write_le_u32(ctx, layout.store_flag_off, 0);
        write_le_u32(ctx, layout.store_min_off, 0);
        write_le_u32(ctx, layout.store_max_off, 0);
        write_le_u32(ctx, layout.block_page_off, block.block_page);

        if max_cycles == 0 {
            return Ok(unpack_outcome(ctx, layout, 0));
        }

        let mut v32 = [0u32; 16];
        let mut v64 = [0u64; 16];
        let mut elapsed = 0u32;

        for &ir_op in &block.ops {
            match ir_op {
                // ---- Context Load / Store ----
                JitOp::LoadCtx8U { dst, offset } => {
                    v32[dst.index()] = u32::from(ctx[offset as usize]);
                }
                JitOp::LoadCtx8S { dst, offset } => {
                    v32[dst.index()] = (ctx[offset as usize] as i8 as i32) as u32;
                }
                JitOp::LoadCtx16U { dst, offset } => {
                    let o = offset as usize;
                    v32[dst.index()] = u32::from(u16::from_le_bytes([ctx[o], ctx[o + 1]]));
                }
                JitOp::LoadCtx16S { dst, offset } => {
                    let o = offset as usize;
                    v32[dst.index()] = (i16::from_le_bytes([ctx[o], ctx[o + 1]]) as i32) as u32;
                }
                JitOp::LoadCtx32 { dst, offset } => {
                    v32[dst.index()] = read_le_u32(ctx, offset);
                }
                JitOp::LoadCtx64 { dst, offset } => {
                    let o = offset as usize;
                    v64[dst.index()] = u64::from_le_bytes([
                        ctx[o],
                        ctx[o + 1],
                        ctx[o + 2],
                        ctx[o + 3],
                        ctx[o + 4],
                        ctx[o + 5],
                        ctx[o + 6],
                        ctx[o + 7],
                    ]);
                }
                JitOp::StoreCtx8 { offset, src } => {
                    ctx[offset as usize] = v32[src.index()] as u8;
                }
                JitOp::StoreCtx16 { offset, src } => {
                    let o = offset as usize;
                    ctx[o..o + 2].copy_from_slice(&(v32[src.index()] as u16).to_le_bytes());
                }
                JitOp::StoreCtx32 { offset, src } => {
                    write_le_u32(ctx, offset, v32[src.index()]);
                }
                JitOp::StoreCtx64 { offset, src } => {
                    let o = offset as usize;
                    ctx[o..o + 8].copy_from_slice(&v64[src.index()].to_le_bytes());
                }

                // ---- Constants & Moves ----
                JitOp::Const32 { dst, value } => v32[dst.index()] = value,
                JitOp::Const64 { dst, value } => v64[dst.index()] = value,
                JitOp::Mov32 { dst, src } => v32[dst.index()] = v32[src.index()],
                JitOp::Mov64 { dst, src } => v64[dst.index()] = v64[src.index()],

                // ---- 32-bit ALU / Bit / Compare / Select ----
                JitOp::Add32 { dst, lhs, rhs } => {
                    v32[dst.index()] = v32[lhs.index()].wrapping_add(v32[rhs.index()]);
                }
                JitOp::Sub32 { dst, lhs, rhs } => {
                    v32[dst.index()] = v32[lhs.index()].wrapping_sub(v32[rhs.index()]);
                }
                JitOp::Mul32 { dst, lhs, rhs } => {
                    v32[dst.index()] = v32[lhs.index()].wrapping_mul(v32[rhs.index()]);
                }
                JitOp::DivU32 { dst, lhs, rhs } => {
                    v32[dst.index()] = v32[lhs.index()].checked_div(v32[rhs.index()]).unwrap_or(0);
                }
                JitOp::DivS32 { dst, lhs, rhs } => {
                    let a = v32[lhs.index()] as i32;
                    let b = v32[rhs.index()] as i32;
                    v32[dst.index()] = if b == 0 { 0 } else { a.wrapping_div(b) as u32 };
                }
                JitOp::RemU32 { dst, lhs, rhs } => {
                    v32[dst.index()] = v32[lhs.index()].checked_rem(v32[rhs.index()]).unwrap_or(0);
                }
                JitOp::RemS32 { dst, lhs, rhs } => {
                    let a = v32[lhs.index()] as i32;
                    let b = v32[rhs.index()] as i32;
                    v32[dst.index()] = if b == 0 { 0 } else { a.wrapping_rem(b) as u32 };
                }
                JitOp::And32 { dst, lhs, rhs } => {
                    v32[dst.index()] = v32[lhs.index()] & v32[rhs.index()];
                }
                JitOp::Or32 { dst, lhs, rhs } => {
                    v32[dst.index()] = v32[lhs.index()] | v32[rhs.index()];
                }
                JitOp::Xor32 { dst, lhs, rhs } => {
                    v32[dst.index()] = v32[lhs.index()] ^ v32[rhs.index()];
                }
                JitOp::Shl32 { dst, lhs, rhs } => {
                    v32[dst.index()] = v32[lhs.index()].wrapping_shl(v32[rhs.index()] & 31);
                }
                JitOp::ShrU32 { dst, lhs, rhs } => {
                    v32[dst.index()] = v32[lhs.index()].wrapping_shr(v32[rhs.index()] & 31);
                }
                JitOp::ShrS32 { dst, lhs, rhs } => {
                    v32[dst.index()] =
                        (v32[lhs.index()] as i32).wrapping_shr(v32[rhs.index()] & 31) as u32;
                }
                JitOp::Rotl32 { dst, lhs, rhs } => {
                    v32[dst.index()] = v32[lhs.index()].rotate_left(v32[rhs.index()] & 31);
                }
                JitOp::Rotr32 { dst, lhs, rhs } => {
                    v32[dst.index()] = v32[lhs.index()].rotate_right(v32[rhs.index()] & 31);
                }
                JitOp::Clz32 { dst, src } => {
                    v32[dst.index()] = v32[src.index()].leading_zeros();
                }
                JitOp::Ctz32 { dst, src } => {
                    v32[dst.index()] = v32[src.index()].trailing_zeros();
                }
                JitOp::Popcnt32 { dst, src } => {
                    v32[dst.index()] = v32[src.index()].count_ones();
                }
                JitOp::Eq32 { dst, lhs, rhs } => {
                    v32[dst.index()] = u32::from(v32[lhs.index()] == v32[rhs.index()]);
                }
                JitOp::Ne32 { dst, lhs, rhs } => {
                    v32[dst.index()] = u32::from(v32[lhs.index()] != v32[rhs.index()]);
                }
                JitOp::LtU32 { dst, lhs, rhs } => {
                    v32[dst.index()] = u32::from(v32[lhs.index()] < v32[rhs.index()]);
                }
                JitOp::LtS32 { dst, lhs, rhs } => {
                    v32[dst.index()] =
                        u32::from((v32[lhs.index()] as i32) < (v32[rhs.index()] as i32));
                }
                JitOp::GtU32 { dst, lhs, rhs } => {
                    v32[dst.index()] = u32::from(v32[lhs.index()] > v32[rhs.index()]);
                }
                JitOp::GtS32 { dst, lhs, rhs } => {
                    v32[dst.index()] =
                        u32::from((v32[lhs.index()] as i32) > (v32[rhs.index()] as i32));
                }
                JitOp::LeU32 { dst, lhs, rhs } => {
                    v32[dst.index()] = u32::from(v32[lhs.index()] <= v32[rhs.index()]);
                }
                JitOp::LeS32 { dst, lhs, rhs } => {
                    v32[dst.index()] =
                        u32::from((v32[lhs.index()] as i32) <= (v32[rhs.index()] as i32));
                }
                JitOp::GeU32 { dst, lhs, rhs } => {
                    v32[dst.index()] = u32::from(v32[lhs.index()] >= v32[rhs.index()]);
                }
                JitOp::GeS32 { dst, lhs, rhs } => {
                    v32[dst.index()] =
                        u32::from((v32[lhs.index()] as i32) >= (v32[rhs.index()] as i32));
                }
                JitOp::Select32 {
                    dst,
                    cond,
                    if_true,
                    if_false,
                } => {
                    v32[dst.index()] = if v32[cond.index()] != 0 {
                        v32[if_true.index()]
                    } else {
                        v32[if_false.index()]
                    };
                }
                JitOp::SignExt8To32 { dst, src } => {
                    v32[dst.index()] = (v32[src.index()] as i8 as i32) as u32;
                }
                JitOp::SignExt16To32 { dst, src } => {
                    v32[dst.index()] = (v32[src.index()] as i16 as i32) as u32;
                }

                // ---- 64-bit ALU / Conversions / Compares ----
                JitOp::Add64 { dst, lhs, rhs } => {
                    v64[dst.index()] = v64[lhs.index()].wrapping_add(v64[rhs.index()]);
                }
                JitOp::Sub64 { dst, lhs, rhs } => {
                    v64[dst.index()] = v64[lhs.index()].wrapping_sub(v64[rhs.index()]);
                }
                JitOp::Mul64 { dst, lhs, rhs } => {
                    v64[dst.index()] = v64[lhs.index()].wrapping_mul(v64[rhs.index()]);
                }
                JitOp::DivU64 { dst, lhs, rhs } => {
                    v64[dst.index()] = v64[lhs.index()].checked_div(v64[rhs.index()]).unwrap_or(0);
                }
                JitOp::DivS64 { dst, lhs, rhs } => {
                    let a = v64[lhs.index()] as i64;
                    let b = v64[rhs.index()] as i64;
                    v64[dst.index()] = if b == 0 { 0 } else { a.wrapping_div(b) as u64 };
                }
                JitOp::RemU64 { dst, lhs, rhs } => {
                    v64[dst.index()] = v64[lhs.index()].checked_rem(v64[rhs.index()]).unwrap_or(0);
                }
                JitOp::RemS64 { dst, lhs, rhs } => {
                    let a = v64[lhs.index()] as i64;
                    let b = v64[rhs.index()] as i64;
                    v64[dst.index()] = if b == 0 { 0 } else { a.wrapping_rem(b) as u64 };
                }
                JitOp::And64 { dst, lhs, rhs } => {
                    v64[dst.index()] = v64[lhs.index()] & v64[rhs.index()];
                }
                JitOp::Or64 { dst, lhs, rhs } => {
                    v64[dst.index()] = v64[lhs.index()] | v64[rhs.index()];
                }
                JitOp::Xor64 { dst, lhs, rhs } => {
                    v64[dst.index()] = v64[lhs.index()] ^ v64[rhs.index()];
                }
                JitOp::Shl64 { dst, lhs, rhs } => {
                    v64[dst.index()] =
                        v64[lhs.index()].wrapping_shl((v64[rhs.index()] & 63) as u32);
                }
                JitOp::ShrU64 { dst, lhs, rhs } => {
                    v64[dst.index()] =
                        v64[lhs.index()].wrapping_shr((v64[rhs.index()] & 63) as u32);
                }
                JitOp::ShrS64 { dst, lhs, rhs } => {
                    v64[dst.index()] = (v64[lhs.index()] as i64)
                        .wrapping_shr((v64[rhs.index()] & 63) as u32)
                        as u64;
                }
                JitOp::ExtendU32To64 { dst, src } => {
                    v64[dst.index()] = u64::from(v32[src.index()]);
                }
                JitOp::ExtendS32To64 { dst, src } => {
                    v64[dst.index()] = (v32[src.index()] as i32 as i64) as u64;
                }
                JitOp::Wrap64To32 { dst, src } => {
                    v32[dst.index()] = v64[src.index()] as u32;
                }
                JitOp::Eq64 { dst, lhs, rhs } => {
                    v32[dst.index()] = u32::from(v64[lhs.index()] == v64[rhs.index()]);
                }
                JitOp::Ne64 { dst, lhs, rhs } => {
                    v32[dst.index()] = u32::from(v64[lhs.index()] != v64[rhs.index()]);
                }
                JitOp::LtU64 { dst, lhs, rhs } => {
                    v32[dst.index()] = u32::from(v64[lhs.index()] < v64[rhs.index()]);
                }
                JitOp::LtS64 { dst, lhs, rhs } => {
                    v32[dst.index()] =
                        u32::from((v64[lhs.index()] as i64) < (v64[rhs.index()] as i64));
                }

                // ---- Guest Memory Ops ----
                JitOp::GuestRead8 { dst, addr } => {
                    v32[dst.index()] = u32::from(bus.read8(v32[addr.index()]));
                }
                JitOp::GuestRead16 { dst, addr } => {
                    v32[dst.index()] = u32::from(bus.read16(v32[addr.index()]));
                }
                JitOp::GuestRead32 { dst, addr } => {
                    v32[dst.index()] = bus.read32(v32[addr.index()]);
                }
                JitOp::GuestWrite8 { addr, val } => {
                    let a = v32[addr.index()];
                    bus.write8(a, v32[val.index()] as u8);
                    record_store_span_in_ctx(ctx, layout, a, 1);
                }
                JitOp::GuestWrite16 { addr, val } => {
                    let a = v32[addr.index()];
                    bus.write16(a, v32[val.index()] as u16);
                    record_store_span_in_ctx(ctx, layout, a, 2);
                }
                JitOp::GuestWrite32 { addr, val } => {
                    let a = v32[addr.index()];
                    bus.write32(a, v32[val.index()]);
                    record_store_span_in_ctx(ctx, layout, a, 4);
                }

                // ---- Control Flow & Accounting ----
                JitOp::AddCycles(cycles) => {
                    elapsed = elapsed.wrapping_add(cycles);
                }
                JitOp::ExitIfZero { cond, next_pc } => {
                    if v32[cond.index()] == 0 {
                        write_le_u32(ctx, layout.pc_off, next_pc);
                        break;
                    }
                }
                JitOp::ExitIfNonZero { cond, next_pc } => {
                    if v32[cond.index()] != 0 {
                        write_le_u32(ctx, layout.pc_off, next_pc);
                        break;
                    }
                }
                JitOp::Exit { next_pc } => {
                    write_le_u32(ctx, layout.pc_off, next_pc);
                    break;
                }
                JitOp::ExitIndirect { target } => {
                    write_le_u32(ctx, layout.pc_off, v32[target.index()]);
                    break;
                }
                JitOp::Bailout { pc, reason } => {
                    write_le_u32(ctx, layout.pc_off, pc);
                    let flags = read_le_u32(ctx, layout.store_flag_off);
                    write_le_u32(ctx, layout.store_flag_off, flags | STORE_FLAG_BAILED_OUT);
                    write_le_u32(ctx, layout.block_page_off, reason);
                    break;
                }
            }
        }

        Ok(unpack_outcome(ctx, layout, elapsed))
    }
}

#[inline]
fn record_store_span_in_ctx(ctx: &mut [u8], layout: &JitContextLayout, addr: u32, width: u32) {
    let end = addr.saturating_add(width - 1);
    let flags = read_le_u32(ctx, layout.store_flag_off);
    if (flags & STORE_FLAG_WROTE_MEMORY) == 0 {
        write_le_u32(ctx, layout.store_flag_off, flags | STORE_FLAG_WROTE_MEMORY);
        write_le_u32(ctx, layout.store_min_off, addr);
        write_le_u32(ctx, layout.store_max_off, end);
    } else {
        let cur_min = read_le_u32(ctx, layout.store_min_off);
        let cur_max = read_le_u32(ctx, layout.store_max_off);
        write_le_u32(ctx, layout.store_min_off, cur_min.min(addr));
        write_le_u32(ctx, layout.store_max_off, cur_max.max(end));
    }
}

#[inline]
fn unpack_outcome(ctx: &[u8], layout: &JitContextLayout, cycles: u32) -> JitExecOutcome {
    let next_pc = read_le_u32(ctx, layout.pc_off);
    let flags = read_le_u32(ctx, layout.store_flag_off);
    let wrote_memory = (flags & STORE_FLAG_WROTE_MEMORY) != 0;
    let bailed_out = (flags & STORE_FLAG_BAILED_OUT) != 0;
    let bailout_reason = if bailed_out {
        read_le_u32(ctx, layout.block_page_off)
    } else {
        0
    };
    let (write_min, write_max) = if wrote_memory {
        (
            read_le_u32(ctx, layout.store_min_off),
            read_le_u32(ctx, layout.store_max_off),
        )
    } else {
        (0, 0)
    };
    JitExecOutcome {
        cycles,
        next_pc,
        bailed_out,
        bailout_reason,
        wrote_memory,
        write_min,
        write_max,
    }
}

#[inline]
fn read_le_u32(buf: &[u8], offset: u32) -> u32 {
    let o = offset as usize;
    u32::from_le_bytes([buf[o], buf[o + 1], buf[o + 2], buf[o + 3]])
}

#[inline]
fn write_le_u32(buf: &mut [u8], offset: u32, val: u32) {
    let o = offset as usize;
    buf[o..o + 4].copy_from_slice(&val.to_le_bytes());
}
