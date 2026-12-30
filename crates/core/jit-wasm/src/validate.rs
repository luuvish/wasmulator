// SPDX-License-Identifier: MIT
//! Clean-room structural, opcode, type, and stack-height validator for
//! WebAssembly 1.0 MVP binary modules.

use alloc::vec::Vec;

use crate::wasm_fmt::{
    check_blocktype, check_valtype, op, valtype, Reader, WASM_MAGIC, WASM_VERSION,
};

/// Maximum declared locals per function accepted by the validator.
const MAX_LOCALS: usize = 50_000;

/// Maximum linear memory pages in WebAssembly 1.0 MVP (`65536 * 64 KiB = 4 GiB`).
const MAX_MEMORY_PAGES: u32 = 65_536;

/// Validation failures reported by [`validate_wasm_module`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum WasmValidateError {
    UnexpectedEof,
    InvalidMagic,
    InvalidVersion,
    InvalidSectionOrder,
    InvalidSectionLength,
    InvalidLeb128,
    InvalidValType,
    InvalidBlockType,
    InvalidFuncType,
    InvalidUtf8,
    InvalidImportKind,
    InvalidLimits,
    MultipleMemories,
    InvalidExportKind,
    DuplicateExport,
    FunctionCodeCountMismatch,
    InvalidTypeIndex,
    InvalidFunctionIndex,
    InvalidLocalIndex,
    TooManyLocals,
    UnsupportedOpcode(u8),
    TypeStackUnderflow,
    TypeMismatch,
    ControlStackUnderflow,
    UnclosedControlBlock,
    InvalidBranchDepth,
    MissingMemory,
    InvalidMemAlign,
    TrailingBytes,
}

/// Summary metadata produced by [`validate_wasm_module`] on a valid binary.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ValidatedModuleInfo {
    /// Number of function signatures in the Type section.
    pub num_types: usize,
    /// Total entries in the Import section.
    pub num_imports: usize,
    /// Number of defined functions in the Function/Code sections.
    pub num_defined_funcs: usize,
    /// Number of entries in the Export section.
    pub num_exports: usize,
    /// Byte offset of the first defined function's code body within the module.
    pub code_body_offset: usize,
    /// Byte length of the first defined function's code body.
    pub code_body_len: usize,
    /// Maximum operand stack height observed across all validated functions.
    pub max_stack_depth: usize,
}

#[derive(Clone, Debug)]
struct FuncSig {
    params: Vec<u8>,
    results: Vec<u8>,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum BlockKind {
    Function,
    Block,
    Loop,
    If,
    Else,
}

#[derive(Copy, Clone, Debug)]
struct CtrlFrame {
    kind: BlockKind,
    result_type: Option<u8>,
    stack_height: usize,
    unreachable: bool,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum StackVal {
    Known(u8),
    Unknown,
}

/// Validates a WebAssembly 1.0 MVP binary module structurally and verifies full
/// operand-type, control-flow, and stack-height soundness for every function body.
pub fn validate_wasm_module(bytes: &[u8]) -> Result<ValidatedModuleInfo, WasmValidateError> {
    let mut r = Reader::new(bytes);
    if r.read_bytes(4)? != WASM_MAGIC {
        return Err(WasmValidateError::InvalidMagic);
    }
    if r.read_bytes(4)? != WASM_VERSION {
        return Err(WasmValidateError::InvalidVersion);
    }

    let mut last_sec_id = 0u8;
    let mut types: Vec<FuncSig> = Vec::new();
    let mut func_types: Vec<usize> = Vec::new();
    let mut num_imported_funcs = 0usize;
    let mut num_imports = 0usize;
    let mut num_defined_funcs = 0usize;
    let mut num_exports = 0usize;
    let mut memory_count = 0usize;
    let mut has_code_section = false;
    let mut code_body_offset = 0usize;
    let mut code_body_len = 0usize;
    let mut max_stack_depth = 0usize;

    while r.remaining() > 0 {
        let sec_id = r.read_u8()?;
        if sec_id != 0 {
            if sec_id > 12 || sec_id <= last_sec_id {
                return Err(WasmValidateError::InvalidSectionOrder);
            }
            last_sec_id = sec_id;
        }
        let sec_len = r.read_u32_leb()? as usize;
        let sec_start = r.pos;
        let sec_bytes = r.read_bytes(sec_len)?;
        let mut sr = Reader::new(sec_bytes);

        match sec_id {
            // Custom section
            0 => {
                let _name = sr.read_str()?;
            }
            // Type section
            1 => {
                let count = sr.read_u32_leb()? as usize;
                for _ in 0..count {
                    if sr.read_u8()? != 0x60 {
                        return Err(WasmValidateError::InvalidFuncType);
                    }
                    let np = sr.read_u32_leb()? as usize;
                    let mut params = Vec::with_capacity(np.min(64));
                    for _ in 0..np {
                        params.push(check_valtype(sr.read_u8()?)?);
                    }
                    let nr = sr.read_u32_leb()? as usize;
                    if nr > 1 {
                        // WebAssembly 1.0 MVP allows at most 1 result value per function.
                        return Err(WasmValidateError::InvalidFuncType);
                    }
                    let mut results = Vec::with_capacity(nr);
                    for _ in 0..nr {
                        results.push(check_valtype(sr.read_u8()?)?);
                    }
                    types.push(FuncSig { params, results });
                }
                if sr.remaining() != 0 {
                    return Err(WasmValidateError::InvalidSectionLength);
                }
            }
            // Import section
            2 => {
                let count = sr.read_u32_leb()? as usize;
                num_imports = count;
                for _ in 0..count {
                    let _module = sr.read_str()?;
                    let _field = sr.read_str()?;
                    let kind = sr.read_u8()?;
                    match kind {
                        // Function import
                        0x00 => {
                            let ty_idx = sr.read_u32_leb()? as usize;
                            if ty_idx >= types.len() {
                                return Err(WasmValidateError::InvalidTypeIndex);
                            }
                            func_types.push(ty_idx);
                            num_imported_funcs += 1;
                        }
                        // Memory import
                        0x02 => {
                            validate_limits(&mut sr, MAX_MEMORY_PAGES)?;
                            memory_count += 1;
                            if memory_count > 1 {
                                return Err(WasmValidateError::MultipleMemories);
                            }
                        }
                        _ => return Err(WasmValidateError::InvalidImportKind),
                    }
                }
                if sr.remaining() != 0 {
                    return Err(WasmValidateError::InvalidSectionLength);
                }
            }
            // Function section
            3 => {
                let count = sr.read_u32_leb()? as usize;
                num_defined_funcs = count;
                for _ in 0..count {
                    let ty_idx = sr.read_u32_leb()? as usize;
                    if ty_idx >= types.len() {
                        return Err(WasmValidateError::InvalidTypeIndex);
                    }
                    func_types.push(ty_idx);
                }
                if sr.remaining() != 0 {
                    return Err(WasmValidateError::InvalidSectionLength);
                }
            }
            // Memory section
            5 => {
                let count = sr.read_u32_leb()? as usize;
                for _ in 0..count {
                    validate_limits(&mut sr, MAX_MEMORY_PAGES)?;
                    memory_count += 1;
                    if memory_count > 1 {
                        return Err(WasmValidateError::MultipleMemories);
                    }
                }
                if sr.remaining() != 0 {
                    return Err(WasmValidateError::InvalidSectionLength);
                }
            }
            // Export section
            7 => {
                let count = sr.read_u32_leb()? as usize;
                num_exports = count;
                let mut seen: Vec<&str> = Vec::with_capacity(count.min(64));
                for _ in 0..count {
                    let name = sr.read_str()?;
                    if seen.contains(&name) {
                        return Err(WasmValidateError::DuplicateExport);
                    }
                    seen.push(name);
                    let kind = sr.read_u8()?;
                    let idx = sr.read_u32_leb()? as usize;
                    match kind {
                        0x00 => {
                            if idx >= func_types.len() {
                                return Err(WasmValidateError::InvalidFunctionIndex);
                            }
                        }
                        0x02 => {
                            if idx >= memory_count {
                                return Err(WasmValidateError::InvalidExportKind);
                            }
                        }
                        _ => return Err(WasmValidateError::InvalidExportKind),
                    }
                }
                if sr.remaining() != 0 {
                    return Err(WasmValidateError::InvalidSectionLength);
                }
            }
            // Code section
            10 => {
                has_code_section = true;
                let count = sr.read_u32_leb()? as usize;
                if count != num_defined_funcs {
                    return Err(WasmValidateError::FunctionCodeCountMismatch);
                }
                for f in 0..count {
                    let body_len = sr.read_u32_leb()? as usize;
                    let body_start = sec_start + sr.pos;
                    let body = sr.read_bytes(body_len)?;
                    if f == 0 {
                        code_body_offset = body_start;
                        code_body_len = body_len;
                    }
                    let sig = &types[func_types[num_imported_funcs + f]];
                    let depth =
                        validate_func_body(body, sig, &types, &func_types, memory_count > 0)?;
                    if depth > max_stack_depth {
                        max_stack_depth = depth;
                    }
                }
                if sr.remaining() != 0 {
                    return Err(WasmValidateError::InvalidSectionLength);
                }
            }
            _ => {}
        }
    }

    if num_defined_funcs > 0 && !has_code_section {
        return Err(WasmValidateError::FunctionCodeCountMismatch);
    }

    Ok(ValidatedModuleInfo {
        num_types: types.len(),
        num_imports,
        num_defined_funcs,
        num_exports,
        code_body_offset,
        code_body_len,
        max_stack_depth,
    })
}

fn validate_limits(r: &mut Reader<'_>, max_allowed: u32) -> Result<(), WasmValidateError> {
    let flags = r.read_u8()?;
    let min = r.read_u32_leb()?;
    if min > max_allowed {
        return Err(WasmValidateError::InvalidLimits);
    }
    match flags {
        0x00 => Ok(()),
        0x01 => {
            let max = r.read_u32_leb()?;
            if max < min || max > max_allowed {
                return Err(WasmValidateError::InvalidLimits);
            }
            Ok(())
        }
        _ => Err(WasmValidateError::InvalidLimits),
    }
}

fn pop_any(stack: &mut Vec<StackVal>, ctrl: &[CtrlFrame]) -> Result<StackVal, WasmValidateError> {
    let frame = ctrl
        .last()
        .ok_or(WasmValidateError::ControlStackUnderflow)?;
    if stack.len() <= frame.stack_height {
        if frame.unreachable {
            return Ok(StackVal::Unknown);
        }
        return Err(WasmValidateError::TypeStackUnderflow);
    }
    Ok(stack.pop().unwrap())
}

fn pop_expected(
    stack: &mut Vec<StackVal>,
    ctrl: &[CtrlFrame],
    expected: u8,
) -> Result<(), WasmValidateError> {
    match pop_any(stack, ctrl)? {
        StackVal::Unknown => Ok(()),
        StackVal::Known(got) if got == expected => Ok(()),
        StackVal::Known(_) => Err(WasmValidateError::TypeMismatch),
    }
}

fn check_label_values(
    stack: &mut Vec<StackVal>,
    ctrl: &[CtrlFrame],
    sig: &FuncSig,
    depth: usize,
    restore: bool,
) -> Result<(), WasmValidateError> {
    if depth >= ctrl.len() {
        return Err(WasmValidateError::InvalidBranchDepth);
    }
    let target_idx = ctrl.len() - 1 - depth;
    let target = ctrl[target_idx];
    let expected_ty: Option<u8> = match target.kind {
        BlockKind::Loop => None,
        BlockKind::Function => sig.results.first().copied(),
        BlockKind::Block | BlockKind::If | BlockKind::Else => target.result_type,
    };
    if let Some(vt) = expected_ty {
        pop_expected(stack, ctrl, vt)?;
        if restore {
            stack.push(StackVal::Known(vt));
        }
    }
    Ok(())
}

fn validate_memarg(
    r: &mut Reader<'_>,
    has_memory: bool,
    max_align: u32,
) -> Result<(), WasmValidateError> {
    if !has_memory {
        return Err(WasmValidateError::MissingMemory);
    }
    let align = r.read_u32_leb()?;
    let _offset = r.read_u32_leb()?;
    if align > max_align {
        return Err(WasmValidateError::InvalidMemAlign);
    }
    Ok(())
}

fn validate_func_body(
    body: &[u8],
    sig: &FuncSig,
    types: &[FuncSig],
    func_types: &[usize],
    has_memory: bool,
) -> Result<usize, WasmValidateError> {
    let mut r = Reader::new(body);

    let mut locals = sig.params.clone();
    let local_groups = r.read_u32_leb()? as usize;
    for _ in 0..local_groups {
        let count = r.read_u32_leb()? as usize;
        let vt = check_valtype(r.read_u8()?)?;
        let new_len = locals
            .len()
            .checked_add(count)
            .ok_or(WasmValidateError::TooManyLocals)?;
        if new_len > MAX_LOCALS {
            return Err(WasmValidateError::TooManyLocals);
        }
        locals.resize(new_len, vt);
    }

    let mut stack: Vec<StackVal> = Vec::with_capacity(32);
    let mut ctrl: Vec<CtrlFrame> = Vec::with_capacity(16);
    ctrl.push(CtrlFrame {
        kind: BlockKind::Function,
        result_type: sig.results.first().copied(),
        stack_height: 0,
        unreachable: false,
    });

    let mut max_depth = 0usize;

    while r.remaining() > 0 {
        let opc = r.read_u8()?;
        match opc {
            op::UNREACHABLE => {
                let frame = ctrl
                    .last_mut()
                    .ok_or(WasmValidateError::ControlStackUnderflow)?;
                frame.unreachable = true;
                stack.truncate(frame.stack_height);
            }
            op::NOP => {}
            op::BLOCK => {
                let rt = check_blocktype(r.read_u8()?)
                    .map_err(|_| WasmValidateError::InvalidBlockType)?;
                ctrl.push(CtrlFrame {
                    kind: BlockKind::Block,
                    result_type: rt,
                    stack_height: stack.len(),
                    unreachable: false,
                });
            }
            op::LOOP => {
                let rt = check_blocktype(r.read_u8()?)
                    .map_err(|_| WasmValidateError::InvalidBlockType)?;
                ctrl.push(CtrlFrame {
                    kind: BlockKind::Loop,
                    result_type: rt,
                    stack_height: stack.len(),
                    unreachable: false,
                });
            }
            op::IF => {
                let rt = check_blocktype(r.read_u8()?)
                    .map_err(|_| WasmValidateError::InvalidBlockType)?;
                pop_expected(&mut stack, &ctrl, valtype::I32)?;
                ctrl.push(CtrlFrame {
                    kind: BlockKind::If,
                    result_type: rt,
                    stack_height: stack.len(),
                    unreachable: false,
                });
            }
            op::ELSE => {
                let frame = *ctrl
                    .last()
                    .ok_or(WasmValidateError::ControlStackUnderflow)?;
                if frame.kind != BlockKind::If {
                    return Err(WasmValidateError::ControlStackUnderflow);
                }
                if let Some(vt) = frame.result_type {
                    pop_expected(&mut stack, &ctrl, vt)?;
                }
                if stack.len() != frame.stack_height {
                    return Err(WasmValidateError::TypeMismatch);
                }
                let frame_mut = ctrl.last_mut().unwrap();
                frame_mut.kind = BlockKind::Else;
                frame_mut.unreachable = false;
            }
            op::END => {
                let frame = *ctrl
                    .last()
                    .ok_or(WasmValidateError::ControlStackUnderflow)?;
                if frame.kind == BlockKind::If && frame.result_type.is_some() {
                    return Err(WasmValidateError::TypeMismatch);
                }
                if ctrl.len() == 1 {
                    for &vt in sig.results.iter().rev() {
                        pop_expected(&mut stack, &ctrl, vt)?;
                    }
                    if stack.len() != frame.stack_height {
                        return Err(WasmValidateError::TypeMismatch);
                    }
                    ctrl.pop();
                    if r.remaining() != 0 {
                        return Err(WasmValidateError::TrailingBytes);
                    }
                    return Ok(max_depth);
                } else {
                    if let Some(vt) = frame.result_type {
                        pop_expected(&mut stack, &ctrl, vt)?;
                    }
                    if stack.len() != frame.stack_height {
                        return Err(WasmValidateError::TypeMismatch);
                    }
                    ctrl.pop();
                    if let Some(vt) = frame.result_type {
                        stack.push(StackVal::Known(vt));
                    }
                }
            }
            op::BR => {
                let depth = r.read_u32_leb()? as usize;
                check_label_values(&mut stack, &ctrl, sig, depth, false)?;
                let frame = ctrl.last_mut().unwrap();
                frame.unreachable = true;
                stack.truncate(frame.stack_height);
            }
            op::BR_IF => {
                let depth = r.read_u32_leb()? as usize;
                pop_expected(&mut stack, &ctrl, valtype::I32)?;
                check_label_values(&mut stack, &ctrl, sig, depth, true)?;
            }
            op::BR_TABLE => {
                let count = r.read_u32_leb()? as usize;
                let mut targets = Vec::with_capacity(count.min(64) + 1);
                for _ in 0..count {
                    targets.push(r.read_u32_leb()? as usize);
                }
                let default_depth = r.read_u32_leb()? as usize;
                pop_expected(&mut stack, &ctrl, valtype::I32)?;

                if default_depth >= ctrl.len() {
                    return Err(WasmValidateError::InvalidBranchDepth);
                }
                let default_arity = label_arity(&ctrl[ctrl.len() - 1 - default_depth], sig);
                for &d in &targets {
                    if d >= ctrl.len() {
                        return Err(WasmValidateError::InvalidBranchDepth);
                    }
                    if label_arity(&ctrl[ctrl.len() - 1 - d], sig) != default_arity {
                        return Err(WasmValidateError::TypeMismatch);
                    }
                }
                check_label_values(&mut stack, &ctrl, sig, default_depth, false)?;
                let frame = ctrl.last_mut().unwrap();
                frame.unreachable = true;
                stack.truncate(frame.stack_height);
            }
            op::RETURN => {
                for &vt in sig.results.iter().rev() {
                    pop_expected(&mut stack, &ctrl, vt)?;
                }
                let frame = ctrl.last_mut().unwrap();
                frame.unreachable = true;
                stack.truncate(frame.stack_height);
            }
            op::CALL => {
                let fidx = r.read_u32_leb()? as usize;
                if fidx >= func_types.len() {
                    return Err(WasmValidateError::InvalidFunctionIndex);
                }
                let callee = &types[func_types[fidx]];
                for &p in callee.params.iter().rev() {
                    pop_expected(&mut stack, &ctrl, p)?;
                }
                for &res in &callee.results {
                    stack.push(StackVal::Known(res));
                }
            }
            op::DROP => {
                let _ = pop_any(&mut stack, &ctrl)?;
            }
            op::SELECT => {
                pop_expected(&mut stack, &ctrl, valtype::I32)?;
                let t2 = pop_any(&mut stack, &ctrl)?;
                let t1 = pop_any(&mut stack, &ctrl)?;
                let res = match (t1, t2) {
                    (StackVal::Known(a), StackVal::Known(b)) if a == b => StackVal::Known(a),
                    (StackVal::Known(a), StackVal::Unknown)
                    | (StackVal::Unknown, StackVal::Known(a)) => StackVal::Known(a),
                    (StackVal::Unknown, StackVal::Unknown) => StackVal::Unknown,
                    _ => return Err(WasmValidateError::TypeMismatch),
                };
                stack.push(res);
            }
            op::LOCAL_GET => {
                let idx = r.read_u32_leb()? as usize;
                let vt = *locals
                    .get(idx)
                    .ok_or(WasmValidateError::InvalidLocalIndex)?;
                stack.push(StackVal::Known(vt));
            }
            op::LOCAL_SET => {
                let idx = r.read_u32_leb()? as usize;
                let vt = *locals
                    .get(idx)
                    .ok_or(WasmValidateError::InvalidLocalIndex)?;
                pop_expected(&mut stack, &ctrl, vt)?;
            }
            op::LOCAL_TEE => {
                let idx = r.read_u32_leb()? as usize;
                let vt = *locals
                    .get(idx)
                    .ok_or(WasmValidateError::InvalidLocalIndex)?;
                pop_expected(&mut stack, &ctrl, vt)?;
                stack.push(StackVal::Known(vt));
            }

            // ---- Memory Loads ----
            op::I32_LOAD8_S | op::I32_LOAD8_U => {
                validate_memarg(&mut r, has_memory, 0)?;
                pop_expected(&mut stack, &ctrl, valtype::I32)?;
                stack.push(StackVal::Known(valtype::I32));
            }
            op::I32_LOAD16_S | op::I32_LOAD16_U => {
                validate_memarg(&mut r, has_memory, 1)?;
                pop_expected(&mut stack, &ctrl, valtype::I32)?;
                stack.push(StackVal::Known(valtype::I32));
            }
            op::I32_LOAD => {
                validate_memarg(&mut r, has_memory, 2)?;
                pop_expected(&mut stack, &ctrl, valtype::I32)?;
                stack.push(StackVal::Known(valtype::I32));
            }
            op::I64_LOAD8_S | op::I64_LOAD8_U => {
                validate_memarg(&mut r, has_memory, 0)?;
                pop_expected(&mut stack, &ctrl, valtype::I32)?;
                stack.push(StackVal::Known(valtype::I64));
            }
            op::I64_LOAD16_S | op::I64_LOAD16_U => {
                validate_memarg(&mut r, has_memory, 1)?;
                pop_expected(&mut stack, &ctrl, valtype::I32)?;
                stack.push(StackVal::Known(valtype::I64));
            }
            op::I64_LOAD32_S | op::I64_LOAD32_U => {
                validate_memarg(&mut r, has_memory, 2)?;
                pop_expected(&mut stack, &ctrl, valtype::I32)?;
                stack.push(StackVal::Known(valtype::I64));
            }
            op::I64_LOAD => {
                validate_memarg(&mut r, has_memory, 3)?;
                pop_expected(&mut stack, &ctrl, valtype::I32)?;
                stack.push(StackVal::Known(valtype::I64));
            }

            // ---- Memory Stores ----
            op::I32_STORE8 => {
                validate_memarg(&mut r, has_memory, 0)?;
                pop_expected(&mut stack, &ctrl, valtype::I32)?;
                pop_expected(&mut stack, &ctrl, valtype::I32)?;
            }
            op::I32_STORE16 => {
                validate_memarg(&mut r, has_memory, 1)?;
                pop_expected(&mut stack, &ctrl, valtype::I32)?;
                pop_expected(&mut stack, &ctrl, valtype::I32)?;
            }
            op::I32_STORE => {
                validate_memarg(&mut r, has_memory, 2)?;
                pop_expected(&mut stack, &ctrl, valtype::I32)?;
                pop_expected(&mut stack, &ctrl, valtype::I32)?;
            }
            op::I64_STORE8 => {
                validate_memarg(&mut r, has_memory, 0)?;
                pop_expected(&mut stack, &ctrl, valtype::I64)?;
                pop_expected(&mut stack, &ctrl, valtype::I32)?;
            }
            op::I64_STORE16 => {
                validate_memarg(&mut r, has_memory, 1)?;
                pop_expected(&mut stack, &ctrl, valtype::I64)?;
                pop_expected(&mut stack, &ctrl, valtype::I32)?;
            }
            op::I64_STORE32 => {
                validate_memarg(&mut r, has_memory, 2)?;
                pop_expected(&mut stack, &ctrl, valtype::I64)?;
                pop_expected(&mut stack, &ctrl, valtype::I32)?;
            }
            op::I64_STORE => {
                validate_memarg(&mut r, has_memory, 3)?;
                pop_expected(&mut stack, &ctrl, valtype::I64)?;
                pop_expected(&mut stack, &ctrl, valtype::I32)?;
            }

            // ---- Constants ----
            op::I32_CONST => {
                let _ = r.read_i32_leb()?;
                stack.push(StackVal::Known(valtype::I32));
            }
            op::I64_CONST => {
                let _ = r.read_i64_leb()?;
                stack.push(StackVal::Known(valtype::I64));
            }

            // ---- i32 Unary ----
            op::I32_EQZ | op::I32_CLZ | op::I32_CTZ | op::I32_POPCNT => {
                pop_expected(&mut stack, &ctrl, valtype::I32)?;
                stack.push(StackVal::Known(valtype::I32));
            }

            // ---- i32 Binary & Compare ----
            op::I32_EQ
            | op::I32_NE
            | op::I32_LT_S
            | op::I32_LT_U
            | op::I32_GT_S
            | op::I32_GT_U
            | op::I32_LE_S
            | op::I32_LE_U
            | op::I32_GE_S
            | op::I32_GE_U
            | op::I32_ADD
            | op::I32_SUB
            | op::I32_MUL
            | op::I32_DIV_S
            | op::I32_DIV_U
            | op::I32_REM_S
            | op::I32_REM_U
            | op::I32_AND
            | op::I32_OR
            | op::I32_XOR
            | op::I32_SHL
            | op::I32_SHR_S
            | op::I32_SHR_U
            | op::I32_ROTL
            | op::I32_ROTR => {
                pop_expected(&mut stack, &ctrl, valtype::I32)?;
                pop_expected(&mut stack, &ctrl, valtype::I32)?;
                stack.push(StackVal::Known(valtype::I32));
            }

            // ---- i64 Comparisons (output i32) ----
            op::I64_EQZ => {
                pop_expected(&mut stack, &ctrl, valtype::I64)?;
                stack.push(StackVal::Known(valtype::I32));
            }
            op::I64_EQ
            | op::I64_NE
            | op::I64_LT_S
            | op::I64_LT_U
            | op::I64_GT_S
            | op::I64_GT_U
            | op::I64_LE_S
            | op::I64_LE_U
            | op::I64_GE_S
            | op::I64_GE_U => {
                pop_expected(&mut stack, &ctrl, valtype::I64)?;
                pop_expected(&mut stack, &ctrl, valtype::I64)?;
                stack.push(StackVal::Known(valtype::I32));
            }

            // ---- i64 Unary & Binary ----
            op::I64_CLZ | op::I64_CTZ | op::I64_POPCNT => {
                pop_expected(&mut stack, &ctrl, valtype::I64)?;
                stack.push(StackVal::Known(valtype::I64));
            }
            op::I64_ADD
            | op::I64_SUB
            | op::I64_MUL
            | op::I64_DIV_S
            | op::I64_DIV_U
            | op::I64_REM_S
            | op::I64_REM_U
            | op::I64_AND
            | op::I64_OR
            | op::I64_XOR
            | op::I64_SHL
            | op::I64_SHR_S
            | op::I64_SHR_U
            | op::I64_ROTL
            | op::I64_ROTR => {
                pop_expected(&mut stack, &ctrl, valtype::I64)?;
                pop_expected(&mut stack, &ctrl, valtype::I64)?;
                stack.push(StackVal::Known(valtype::I64));
            }

            // ---- Conversions ----
            op::I32_WRAP_I64 => {
                pop_expected(&mut stack, &ctrl, valtype::I64)?;
                stack.push(StackVal::Known(valtype::I32));
            }
            op::I64_EXTEND_I32_S | op::I64_EXTEND_I32_U => {
                pop_expected(&mut stack, &ctrl, valtype::I32)?;
                stack.push(StackVal::Known(valtype::I64));
            }

            other => return Err(WasmValidateError::UnsupportedOpcode(other)),
        }

        if stack.len() > max_depth {
            max_depth = stack.len();
        }
    }

    Err(WasmValidateError::UnclosedControlBlock)
}

#[inline]
fn label_arity(frame: &CtrlFrame, sig: &FuncSig) -> Option<u8> {
    match frame.kind {
        BlockKind::Loop => None,
        BlockKind::Function => sig.results.first().copied(),
        BlockKind::Block | BlockKind::If | BlockKind::Else => frame.result_type,
    }
}
