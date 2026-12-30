// SPDX-License-Identifier: MIT
//! Core platform contracts between wasmulator system engines (`sys-*`) and host runtimes
//! (`apps/web`, `apps/cli`).
//!
//! This crate is `no_std + alloc` compatible and carries zero OS, browser, or GPU crate
//! dependencies.

#![cfg_attr(not(feature = "std"), no_std)]

extern crate alloc;

pub mod audio;
pub mod cheat;
pub mod debug;
pub mod input;
pub mod machine;
pub mod savestate;
pub mod storage;
pub mod system;
pub mod video;

pub use audio::{AudioSink, NullAudioSink, SliceAudioSink, VecAudioSink, CANONICAL_SAMPLE_RATE_HZ};
pub use cheat::{
    CheatCodeDecoder, CheatDecodeError, CheatEntry, CheatKind, CheatTable, CheatWidth,
};
pub use debug::{
    Breakpoint, BreakpointKind, CpuTraceRecord, DebugInspector, DebugProbe, DisasmLine,
    MemoryRegionDesc, RegisterEntry, VideoDebugSnapshot, VideoLayerInfo,
};
pub use input::{
    button_bits, mic_flags, pointer_flags, InputFrame, INPUT_AXES_PER_PORT, INPUT_FRAME_BYTES,
    INPUT_FRAME_V1_BYTES, INPUT_PORT_COUNT,
};
pub use machine::{FrameContext, Machine};
pub use savestate::{SaveStateError, SaveStateReader, SaveStateWriter, SectionInfo};
pub use storage::{
    BlockStorage, EmptyFirmwareProvider, FirmwareProvider, MemoryBlockStorage,
    MemoryFirmwareProvider, StorageError,
};
pub use system::{
    AxisDescriptor, ButtonDescriptor, CoreError, DisplayDescriptor, FirmwareSlotDescriptor,
    FrameStats, InputDeviceKind, InputPortDescriptor, KeyboardLayout, MediaSlotDescriptor,
    ResetKind, StepStats, SystemDescriptor, SystemId,
};
pub use video::{
    DisplayFrameMeta, GpuCommand, GpuCommandBuffer, GpuCommandIter, GpuCommandOpcode,
    GpuCommandSink, InterlaceField, OwnedFramebuffer, PixelFormat, ShaderPipelineId, VideoSink,
    VideoSurface, GPU_COMMAND_STREAM_MAGIC, GPU_COMMAND_STREAM_VERSION,
};
