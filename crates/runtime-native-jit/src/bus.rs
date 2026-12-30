// SPDX-License-Identifier: MIT
//! C-ABI memory bus vtable bridging compiled Cranelift native code safely back
//! into any Rust [`wasmulator_runtime_jit::JitMemoryBus`] implementation.

use core::ffi::c_void;

use wasmulator_runtime_jit::JitMemoryBus;

/// C-ABI function signature of every compiled native Cranelift basic block:
/// `(ctx_ptr, max_cycles, bus_ptr, vtable_ptr) -> elapsed_cycles`.
pub(crate) type NativeBlockFn =
    unsafe extern "C" fn(*mut u8, u32, *mut c_void, *const NativeBusVtable) -> u32;

/// Static C-ABI dispatch table of monomorphized memory bus trampolines passed
/// to compiled Cranelift code on each block invocation.
///
/// Using a static per-type `NativeBusVtable` avoids heap allocations, avoids
/// dynamic symbol registration per bus type, and preserves static dispatch
/// inside each monomorphized trampoline.
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct NativeBusVtable {
    /// Reads an 8-bit unsigned value from guest address `addr`, zero-extended to `u32`.
    pub read8: unsafe extern "C" fn(*mut c_void, u32) -> u32,
    /// Reads a 16-bit unsigned value from guest address `addr`, zero-extended to `u32`.
    pub read16: unsafe extern "C" fn(*mut c_void, u32) -> u32,
    /// Reads a 32-bit value from guest address `addr`.
    pub read32: unsafe extern "C" fn(*mut c_void, u32) -> u32,
    /// Writes the low 8 bits of `val` to guest address `addr`.
    pub write8: unsafe extern "C" fn(*mut c_void, u32, u32),
    /// Writes the low 16 bits of `val` to guest address `addr`.
    pub write16: unsafe extern "C" fn(*mut c_void, u32, u32),
    /// Writes 32-bit `val` to guest address `addr`.
    pub write32: unsafe extern "C" fn(*mut c_void, u32, u32),
}

impl NativeBusVtable {
    /// Byte offset of `read8` within [`NativeBusVtable`].
    pub(crate) const OFF_READ8: i32 = core::mem::offset_of!(Self, read8) as i32;
    /// Byte offset of `read16` within [`NativeBusVtable`].
    pub(crate) const OFF_READ16: i32 = core::mem::offset_of!(Self, read16) as i32;
    /// Byte offset of `read32` within [`NativeBusVtable`].
    pub(crate) const OFF_READ32: i32 = core::mem::offset_of!(Self, read32) as i32;
    /// Byte offset of `write8` within [`NativeBusVtable`].
    pub(crate) const OFF_WRITE8: i32 = core::mem::offset_of!(Self, write8) as i32;
    /// Byte offset of `write16` within [`NativeBusVtable`].
    pub(crate) const OFF_WRITE16: i32 = core::mem::offset_of!(Self, write16) as i32;
    /// Byte offset of `write32` within [`NativeBusVtable`].
    pub(crate) const OFF_WRITE32: i32 = core::mem::offset_of!(Self, write32) as i32;

    /// Constructs the monomorphized C-ABI vtable for concrete bus type `B`.
    #[inline]
    #[must_use]
    pub const fn for_bus<B: JitMemoryBus>() -> Self {
        Self {
            read8: trampoline_read8::<B>,
            read16: trampoline_read16::<B>,
            read32: trampoline_read32::<B>,
            write8: trampoline_write8::<B>,
            write16: trampoline_write16::<B>,
            write32: trampoline_write32::<B>,
        }
    }
}

/// Monomorphized C-ABI trampoline forwarding `GuestRead8` to `B::read8`.
unsafe extern "C" fn trampoline_read8<B: JitMemoryBus>(bus_ptr: *mut c_void, addr: u32) -> u32 {
    // SAFETY: `bus_ptr` originates from `&mut B` in `execute_native_fn`, remains valid
    // and properly aligned for the entire synchronous JIT invocation, and trampolines
    // execute sequentially without re-entrancy or aliasing.
    let bus = unsafe { &mut *bus_ptr.cast::<B>() };
    u32::from(bus.read8(addr))
}

/// Monomorphized C-ABI trampoline forwarding `GuestRead16` to `B::read16`.
unsafe extern "C" fn trampoline_read16<B: JitMemoryBus>(bus_ptr: *mut c_void, addr: u32) -> u32 {
    // SAFETY: `bus_ptr` originates from `&mut B` in `execute_native_fn`, remains valid
    // and properly aligned for the entire synchronous JIT invocation, and trampolines
    // execute sequentially without re-entrancy or aliasing.
    let bus = unsafe { &mut *bus_ptr.cast::<B>() };
    u32::from(bus.read16(addr))
}

/// Monomorphized C-ABI trampoline forwarding `GuestRead32` to `B::read32`.
unsafe extern "C" fn trampoline_read32<B: JitMemoryBus>(bus_ptr: *mut c_void, addr: u32) -> u32 {
    // SAFETY: `bus_ptr` originates from `&mut B` in `execute_native_fn`, remains valid
    // and properly aligned for the entire synchronous JIT invocation, and trampolines
    // execute sequentially without re-entrancy or aliasing.
    let bus = unsafe { &mut *bus_ptr.cast::<B>() };
    bus.read32(addr)
}

/// Monomorphized C-ABI trampoline forwarding `GuestWrite8` to `B::write8`.
unsafe extern "C" fn trampoline_write8<B: JitMemoryBus>(
    bus_ptr: *mut c_void,
    addr: u32,
    val: u32,
) {
    // SAFETY: `bus_ptr` originates from `&mut B` in `execute_native_fn`, remains valid
    // and properly aligned for the entire synchronous JIT invocation, and trampolines
    // execute sequentially without re-entrancy or aliasing.
    let bus = unsafe { &mut *bus_ptr.cast::<B>() };
    bus.write8(addr, val as u8);
}

/// Monomorphized C-ABI trampoline forwarding `GuestWrite16` to `B::write16`.
unsafe extern "C" fn trampoline_write16<B: JitMemoryBus>(
    bus_ptr: *mut c_void,
    addr: u32,
    val: u32,
) {
    // SAFETY: `bus_ptr` originates from `&mut B` in `execute_native_fn`, remains valid
    // and properly aligned for the entire synchronous JIT invocation, and trampolines
    // execute sequentially without re-entrancy or aliasing.
    let bus = unsafe { &mut *bus_ptr.cast::<B>() };
    bus.write16(addr, val as u16);
}

/// Monomorphized C-ABI trampoline forwarding `GuestWrite32` to `B::write32`.
unsafe extern "C" fn trampoline_write32<B: JitMemoryBus>(
    bus_ptr: *mut c_void,
    addr: u32,
    val: u32,
) {
    // SAFETY: `bus_ptr` originates from `&mut B` in `execute_native_fn`, remains valid
    // and properly aligned for the entire synchronous JIT invocation, and trampolines
    // execute sequentially without re-entrancy or aliasing.
    let bus = unsafe { &mut *bus_ptr.cast::<B>() };
    bus.write32(addr, val);
}
