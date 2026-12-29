// SPDX-License-Identifier: MIT
//! Clean-room PSP HLE OS Kernel (`PspHleKernel`) unifying:
//! - [`nid`]: Public user-mode NID resolver & O(1) dense syscall table
//! - [`thread`]: `ThreadManForUser` preemptive/cooperative threads, semas, event flags, mutexes,
//!   lwmutexes, callbacks, alarms, and microsecond clock
//! - [`sysmem`]: `SysMemUserForUser` & `LoadExecForUser`
//! - [`io`]: `IoFileMgrForUser` & `sceUmdUser` (`umd0:/`, `disc0:/`, `ms0:/`, `flash0:/`)
//! - [`display_ge`]: `sceDisplay` & `sceGe_user`
//! - [`ctrl`]: `sceCtrl` digital + 2-axis analog stick sampling
//! - [`audio_media`]: `sceAudio`, `sceSasCore`, `sceMpeg`, `sceAtrac3plus`, `sceMp3`
//! - [`sys_net`]: `sceRtc`, `scePower`, `sceUtility` (Web JSON modal bridge + CLI auto-confirm),
//!   `sceFont` (open procedural fallback + optional BYO font), and local loopback `sceNet*`

pub mod audio_media;
pub mod ctrl;
pub mod display_ge;
pub mod io;
pub mod nid;
pub mod sys_net;
pub mod sysmem;
pub mod thread;

use serde::{Deserialize, Serialize};
use wasmulator_cpu_mips_allegrex::{reg, AllegrexState, SyscallAction};
use wasmulator_psp_ge::PspGe;
use wasmulator_sound_psp::{AudioChannelFormat, PspAudioMixer, SasCore, SasOutputMode};

use crate::bus::{PspMemory, EDRAM_BASE, EDRAM_BYTES};
use crate::loader::UmdDisc;
use crate::profile::PspConfig;

pub use audio_media::{AtracSlot, AudioMediaHleState, Mp3Slot, MpegHleState};
pub use ctrl::{
    psp_ctrl, CtrlLatch, CtrlSample, CtrlState, PSP_CTRL_MODE_ANALOG, PSP_CTRL_MODE_DIGITAL,
};
pub use display_ge::{
    DisplayGeState, GeCallbackEntry, GeQueueEntry, PSP_DISPLAY_PIXEL_FORMAT_4444,
    PSP_DISPLAY_PIXEL_FORMAT_5551, PSP_DISPLAY_PIXEL_FORMAT_565, PSP_DISPLAY_PIXEL_FORMAT_8888,
};
pub use io::{IoVfsState, Ms0VfsSnapshot, MS0_CONTAINER_MAGIC};
pub use nid::{
    encode_import_stub, nid_for_syscall, resolve_nid, syscall_from_code, NidEntry, SyscallId,
    NID_TABLE, SYSCALL_CALLBACK_RET_TRAMPOLINE, SYSCALL_THREAD_EXIT_TRAMPOLINE,
    SYSCALL_UNKNOWN_BASE,
};
pub use sys_net::{
    procedural_glyph_8x8, PspUtilityDialogRequest, PspUtilityDialogResponse, PspUtilityMsgOptions,
    PspUtilitySaveDataMode, SysNetHleState, LOOPBACK_ETHER_ADDR, PSP_RTC_BASE_EPOCH_US,
    PSP_UNIX_BASE_EPOCH_SECS, PSP_UTILITY_DIALOG_FINISHED, PSP_UTILITY_DIALOG_INIT,
    PSP_UTILITY_DIALOG_NONE, PSP_UTILITY_DIALOG_QUIT, PSP_UTILITY_DIALOG_VISIBLE,
};
pub use sysmem::{MemBlock, SysMemState, PSP_DEVKIT_VERSION};
pub use thread::{
    PspAlarm, PspCallback, PspEventFlag, PspLwMutex, PspMutex, PspSema, PspThread,
    SavedThreadContext, ThreadManState, ThreadState, WaitReason,
};

/// Complete pure-guest serializable PSP HLE OS Kernel state.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PspHleKernel {
    pub threads: ThreadManState,
    pub sysmem: SysMemState,
    pub io: IoVfsState,
    pub display: DisplayGeState,
    pub ctrl: CtrlState,
    pub audio_media: AudioMediaHleState,
    pub sys_net: SysNetHleState,
    pub unknown_nids: Vec<(String, u32)>,
    pub syscalls_dispatched: u64,
    pub should_yield: bool,
    /// Virtual CPU cycles charged by synchronous HLE ops (GE/DMAC/memcpy) since last quantum drain.
    #[serde(skip)]
    pub pending_hle_cycles: u64,
}

impl Default for PspHleKernel {
    fn default() -> Self {
        Self::new(32 * 1024 * 1024)
    }
}

impl PspHleKernel {
    pub fn new(ram_bytes: usize) -> Self {
        Self {
            threads: ThreadManState::new(),
            sysmem: SysMemState::new(ram_bytes),
            io: IoVfsState::new(),
            display: DisplayGeState::new(),
            ctrl: CtrlState::new(),
            audio_media: AudioMediaHleState::new(),
            sys_net: SysNetHleState::new(),
            unknown_nids: Vec::new(),
            syscalls_dispatched: 0,
            should_yield: false,
            pending_hle_cycles: 0,
        }
    }

    /// Resets volatile kernel state while keeping persistent `ms0:/` Memory Stick contents intact.
    pub fn reset_keep_ms0(&mut self, ram_bytes: usize, default_cwd: &str) {
        self.threads.reset();
        self.sysmem.reset(ram_bytes);
        self.io.reset_handles_keep_ms0(default_cwd);
        self.display.reset();
        self.ctrl.reset();
        self.audio_media.reset();
        self.sys_net.reset();
        self.unknown_nids.clear();
        self.syscalls_dispatched = 0;
        self.should_yield = false;
        self.pending_hle_cycles = 0;
    }

    /// Charges virtual CPU cycles for synchronous HLE operations (GE lists, DMAC, kernel memcpy)
    /// so guest timing loops advance simulated time realistically and frame budgets hold.
    #[inline]
    fn charge_hle_cycles(&mut self, cycles: u64) -> bool {
        if cycles == 0 {
            return false;
        }
        let cpu_mhz = self.sys_net.cpu_freq_mhz.max(1);
        self.threads.advance_cycles(cycles, cpu_mhz);
        self.pending_hle_cycles = self.pending_hle_cycles.saturating_add(cycles);
        cycles >= 512
    }

    /// Delivers fresh `SceCtrlData` samples and wakes threads blocked on `sceCtrlReadBuffer*`
    /// once a new VBlank/sampling period has begun.
    pub fn poll_ctrl_read_waiters(&mut self, mem: &mut PspMemory) -> bool {
        let vcount = self.display.vcount;
        let mut woke_any = false;
        for t in &mut self.threads.threads {
            let ctrl_args = match t.state {
                ThreadState::Waiting {
                    reason:
                        WaitReason::CtrlRead {
                            target_vcount,
                            dst_addr,
                            count,
                            positive,
                        },
                    ..
                } if vcount >= target_vcount => Some((dst_addr, count as usize, positive)),
                _ => None,
            };
            if let Some((dst_addr, count, positive)) = ctrl_args {
                let written = self
                    .ctrl
                    .write_samples_to_mem(dst_addr, count, positive, mem);
                t.ctx.gpr[reg::V0] = written as u32;
                t.state = ThreadState::Ready;
                self.ctrl.last_read_vcount = Some(vcount);
                woke_any = true;
            }
        }
        woke_any
    }

    /// Resolves `(library, nid)` to a 20-bit syscall code, dynamically assigning an unknown-stub
    /// slot if not yet mapped so optional/unimplemented calls return `0` without crashing.
    pub fn allocate_syscall_code(&mut self, library: &str, nid: u32) -> u32 {
        if let Some(id) = resolve_nid(library, nid) {
            return id as u32;
        }
        if let Some(pos) = self
            .unknown_nids
            .iter()
            .position(|(lib, n)| *n == nid && lib == library)
        {
            return SYSCALL_UNKNOWN_BASE + pos as u32;
        }
        let idx = self.unknown_nids.len() as u32;
        self.unknown_nids.push((library.to_string(), nid));
        SYSCALL_UNKNOWN_BASE + idx
    }

    /// Retries any threads blocked on `WaitReason::AudioDrain` after the mixer drains frames.
    pub fn poll_audio_drain_waiters(&mut self, mixer: &mut PspAudioMixer, mem: &PspMemory) -> bool {
        let mut woke_any = false;
        for t in &mut self.threads.threads {
            let drain_args = match t.state {
                ThreadState::Waiting {
                    reason:
                        WaitReason::AudioDrain {
                            channel,
                            buf_addr,
                            left_vol,
                            right_vol,
                            is_src,
                        },
                    ..
                } => Some((channel, buf_addr, left_vol, right_vol, is_src)),
                _ => None,
            };
            if let Some((ch, buf_addr, lv, rv, is_src)) = drain_args {
                let res = if is_src {
                    self.audio_media.audio_src_output(mixer, lv, buf_addr, mem)
                } else {
                    self.audio_media
                        .audio_output_panned(mixer, ch, lv, rv, buf_addr, mem)
                };
                if let Ok(queued) = res {
                    t.ctx.gpr[reg::V0] = queued as u32;
                    t.state = ThreadState::Ready;
                    woke_any = true;
                }
            }
        }
        woke_any
    }

    /// Central O(1) syscall dispatcher invoked directly from `BusMips::on_syscall`.
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_syscall(
        &mut self,
        code: u32,
        cpu: &mut AllegrexState,
        mem: &mut PspMemory,
        ge: &mut PspGe,
        mixer: &mut PspAudioMixer,
        sas: &mut SasCore,
        umd: Option<&mut UmdDisc>,
        has_byo_font: bool,
        config: &PspConfig,
    ) -> SyscallAction {
        self.syscalls_dispatched = self.syscalls_dispatched.saturating_add(1);

        // Internal kernel trampolines
        if code == SYSCALL_THREAD_EXIT_TRAMPOLINE {
            let exit_status = cpu.read_gpr(reg::V0 as u8) as i32;
            self.threads
                .exit_thread(exit_status, false, &mut self.sysmem, cpu);
            self.should_yield = true;
            return SyscallAction::Yield;
        }
        if code == SYSCALL_CALLBACK_RET_TRAMPOLINE {
            self.threads.finish_callback_return(cpu);
            self.should_yield = true;
            return SyscallAction::Yield;
        }
        if code >= SYSCALL_UNKNOWN_BASE {
            cpu.write_gpr(reg::V0 as u8, 0);
            return SyscallAction::Continue;
        }

        let Some(id) = syscall_from_code(code) else {
            cpu.write_gpr(reg::V0 as u8, 0);
            return SyscallAction::Continue;
        };

        let a0 = cpu.read_gpr(reg::A0 as u8);
        let a1 = cpu.read_gpr(reg::A1 as u8);
        let a2 = cpu.read_gpr(reg::A2 as u8);
        let a3 = cpu.read_gpr(reg::A3 as u8);
        let t0 = cpu.read_gpr(reg::T0 as u8);
        let t1 = cpu.read_gpr(reg::T1 as u8);
        let t2 = cpu.read_gpr(reg::T2 as u8);
        let gp = cpu.read_gpr(reg::GP as u8);

        let mut yield_now = false;

        use SyscallId::*;
        match id {
            // ================= ThreadManForUser =================
            KernelCreateThread => {
                let name = mem.read_cstr(a0, 64);
                let tid =
                    self.threads
                        .create_thread(&name, a1, a2 as i32, a3, t0, gp, &mut self.sysmem);
                cpu.write_gpr(reg::V0 as u8, tid as u32);
            }
            KernelStartThread => {
                let (ret, switched) = self.threads.start_thread(a0 as i32, a1, a2, mem, cpu);
                if !switched {
                    cpu.write_gpr(reg::V0 as u8, ret as u32);
                }
                yield_now = switched;
            }
            KernelExitThread => {
                self.threads
                    .exit_thread(a0 as i32, false, &mut self.sysmem, cpu);
                yield_now = true;
            }
            KernelExitDeleteThread => {
                self.threads
                    .exit_thread(a0 as i32, true, &mut self.sysmem, cpu);
                yield_now = true;
            }
            KernelDeleteThread => {
                let ret = self.threads.delete_thread(a0 as i32, &mut self.sysmem);
                cpu.write_gpr(reg::V0 as u8, ret as u32);
            }
            KernelDelayThread => {
                self.threads.delay_thread(a0, false, cpu);
                yield_now = true;
            }
            KernelDelayThreadCB => {
                let (_, ran_cb) = self.threads.check_callback(cpu);
                if ran_cb {
                    yield_now = true;
                } else {
                    self.threads.delay_thread(a0, true, cpu);
                    yield_now = true;
                }
            }
            KernelSleepThread => {
                self.threads.sleep_thread(false, cpu);
                yield_now = true;
            }
            KernelSleepThreadCB => {
                let (_, ran_cb) = self.threads.check_callback(cpu);
                if ran_cb {
                    yield_now = true;
                } else {
                    self.threads.sleep_thread(true, cpu);
                    yield_now = true;
                }
            }
            KernelWakeupThread => {
                let (ret, switched) = self.threads.wakeup_thread(a0 as i32, cpu);
                if !switched {
                    cpu.write_gpr(reg::V0 as u8, ret as u32);
                }
                yield_now = switched;
            }
            KernelGetThreadId => {
                cpu.write_gpr(reg::V0 as u8, self.threads.current_tid as u32);
            }
            KernelGetThreadCurrentPriority => {
                let prio = self
                    .threads
                    .threads
                    .iter()
                    .find(|t| t.uid == self.threads.current_tid)
                    .map_or(32, |t| t.priority);
                cpu.write_gpr(reg::V0 as u8, prio as u32);
            }
            KernelChangeThreadPriority => {
                let target_tid = if a0 == 0 {
                    self.threads.current_tid
                } else {
                    a0 as i32
                };
                if let Some(t) = self
                    .threads
                    .threads
                    .iter_mut()
                    .find(|t| t.uid == target_tid)
                {
                    let new_p = if a1 == 0 {
                        t.init_priority
                    } else {
                        (a1 as i32).clamp(8, 111)
                    };
                    t.priority = new_p;
                    cpu.write_gpr(reg::V0 as u8, 0);
                } else {
                    cpu.write_gpr(reg::V0 as u8, thread::SCE_KERNEL_ERROR_UNKNOWN_THID as u32);
                }
            }
            KernelWaitThreadEnd | KernelWaitThreadEndCB => {
                let target_tid = a0 as i32;
                let already_ended = self
                    .threads
                    .threads
                    .iter()
                    .find(|t| t.uid == target_tid)
                    .is_none_or(|t| matches!(t.state, ThreadState::Dormant | ThreadState::Stopped));
                if already_ended {
                    cpu.write_gpr(reg::V0 as u8, 0);
                } else {
                    let timeout_us = if a1 != 0 {
                        Some(
                            self.threads
                                .system_time_us
                                .saturating_add(u64::from(mem.read32(a1))),
                        )
                    } else {
                        None
                    };
                    self.threads.wait_current_thread(
                        WaitReason::ThreadEnd {
                            target_uid: target_tid,
                            timeout_us,
                        },
                        id == KernelWaitThreadEndCB,
                        cpu,
                    );
                    yield_now = true;
                }
            }
            KernelTerminateThread => {
                let ret = self
                    .threads
                    .terminate_thread(a0 as i32, false, &mut self.sysmem);
                cpu.write_gpr(reg::V0 as u8, ret as u32);
            }
            KernelTerminateDeleteThread => {
                let ret = self
                    .threads
                    .terminate_thread(a0 as i32, true, &mut self.sysmem);
                cpu.write_gpr(reg::V0 as u8, ret as u32);
            }
            KernelReferThreadStatus => {
                let target_tid = if a0 == 0 {
                    self.threads.current_tid
                } else {
                    a0 as i32
                };
                if let Some(t) = self.threads.threads.iter().find(|t| t.uid == target_tid) {
                    if a1 != 0 {
                        // SceKernelThreadInfo header fields
                        mem.write32(a1, 108);
                        mem.write_cstr(a1.wrapping_add(4), 32, &t.name);
                        mem.write32(a1.wrapping_add(36), t.attr);
                        mem.write32(a1.wrapping_add(40), t.state.psp_status_bits());
                        mem.write32(a1.wrapping_add(44), t.entry_pc);
                        mem.write32(a1.wrapping_add(48), t.stack_base);
                        mem.write32(a1.wrapping_add(52), t.stack_size);
                        mem.write32(a1.wrapping_add(56), t.gp);
                        mem.write32(a1.wrapping_add(60), t.init_priority as u32);
                        mem.write32(a1.wrapping_add(64), t.priority as u32);
                        mem.write32(a1.wrapping_add(84), t.exit_status as u32);
                    }
                    cpu.write_gpr(reg::V0 as u8, 0);
                } else {
                    cpu.write_gpr(reg::V0 as u8, thread::SCE_KERNEL_ERROR_UNKNOWN_THID as u32);
                }
            }
            KernelRotateThreadReadyQueue => {
                let tid = self.threads.current_tid;
                self.threads.rotate_thread_to_back(tid);
                cpu.write_gpr(reg::V0 as u8, 0);
                self.threads.reschedule(cpu);
                yield_now = true;
            }
            KernelSuspendThread => {
                if let Some(t) = self.threads.threads.iter_mut().find(|t| t.uid == a0 as i32) {
                    t.state = ThreadState::Suspended;
                    cpu.write_gpr(reg::V0 as u8, 0);
                } else {
                    cpu.write_gpr(reg::V0 as u8, thread::SCE_KERNEL_ERROR_UNKNOWN_THID as u32);
                }
            }
            KernelResumeThread => {
                if let Some(t) = self.threads.threads.iter_mut().find(|t| t.uid == a0 as i32) {
                    if t.state == ThreadState::Suspended {
                        t.state = ThreadState::Ready;
                    }
                    cpu.write_gpr(reg::V0 as u8, 0);
                } else {
                    cpu.write_gpr(reg::V0 as u8, thread::SCE_KERNEL_ERROR_UNKNOWN_THID as u32);
                }
            }
            KernelCreateSema => {
                let name = mem.read_cstr(a0, 64);
                let uid = self.threads.create_sema(&name, a1, a2 as i32, a3 as i32);
                cpu.write_gpr(reg::V0 as u8, uid as u32);
            }
            KernelSignalSema => {
                let (ret, switched) = self.threads.signal_sema(a0 as i32, a1 as i32, cpu);
                if !switched {
                    cpu.write_gpr(reg::V0 as u8, ret as u32);
                }
                yield_now = switched;
            }
            KernelWaitSema | KernelWaitSemaCB | KernelPollSema => {
                let (ret, blocked) = self.threads.wait_sema(
                    a0 as i32,
                    a1 as i32,
                    if id == KernelPollSema { 0 } else { a2 },
                    id == KernelPollSema,
                    id == KernelWaitSemaCB,
                    mem,
                    cpu,
                );
                if !blocked {
                    cpu.write_gpr(reg::V0 as u8, ret as u32);
                }
                yield_now = blocked;
            }
            KernelDeleteSema => {
                let ret = self.threads.delete_sema(a0 as i32);
                cpu.write_gpr(reg::V0 as u8, ret as u32);
            }
            KernelCreateEventFlag => {
                let name = mem.read_cstr(a0, 64);
                let uid = self.threads.create_event_flag(&name, a1, a2);
                cpu.write_gpr(reg::V0 as u8, uid as u32);
            }
            KernelSetEventFlag => {
                let (ret, switched) = self.threads.set_event_flag(a0 as i32, a1, mem, cpu);
                if !switched {
                    cpu.write_gpr(reg::V0 as u8, ret as u32);
                }
                yield_now = switched;
            }
            KernelClearEventFlag => {
                let ret = self.threads.clear_event_flag(a0 as i32, a1);
                cpu.write_gpr(reg::V0 as u8, ret as u32);
            }
            KernelWaitEventFlag | KernelWaitEventFlagCB | KernelPollEventFlag => {
                let (ret, blocked) = self.threads.wait_event_flag(
                    a0 as i32,
                    a1,
                    a2,
                    a3,
                    if id == KernelPollEventFlag { 0 } else { t0 },
                    id == KernelPollEventFlag,
                    id == KernelWaitEventFlagCB,
                    mem,
                    cpu,
                );
                if !blocked {
                    cpu.write_gpr(reg::V0 as u8, ret as u32);
                }
                yield_now = blocked;
            }
            KernelDeleteEventFlag => {
                let ret = self.threads.delete_event_flag(a0 as i32);
                cpu.write_gpr(reg::V0 as u8, ret as u32);
            }
            KernelCreateMutex => {
                let name = mem.read_cstr(a0, 64);
                let uid = self.threads.create_mutex(&name, a1, a2 as i32);
                cpu.write_gpr(reg::V0 as u8, uid as u32);
            }
            KernelLockMutex | KernelTryLockMutex => {
                let (ret, blocked) = self.threads.lock_mutex(
                    a0 as i32,
                    a1 as i32,
                    if id == KernelTryLockMutex { 0 } else { a2 },
                    id == KernelTryLockMutex,
                    mem,
                    cpu,
                );
                if !blocked {
                    cpu.write_gpr(reg::V0 as u8, ret as u32);
                }
                yield_now = blocked;
            }
            KernelUnlockMutex => {
                let (ret, switched) = self.threads.unlock_mutex(a0 as i32, a1 as i32, cpu);
                if !switched {
                    cpu.write_gpr(reg::V0 as u8, ret as u32);
                }
                yield_now = switched;
            }
            KernelDeleteMutex => {
                let ret = self.threads.delete_mutex(a0 as i32);
                cpu.write_gpr(reg::V0 as u8, ret as u32);
            }
            KernelCreateLwMutex => {
                let name = mem.read_cstr(a1, 64);
                let ret = self.threads.create_lw_mutex(a0, &name, a2, a3 as i32, mem);
                cpu.write_gpr(reg::V0 as u8, ret as u32);
            }
            KernelLockLwMutex | KernelTryLockLwMutex => {
                let (ret, blocked) = self.threads.lock_lw_mutex(
                    a0,
                    a1 as i32,
                    if id == KernelTryLockLwMutex { 0 } else { a2 },
                    id == KernelTryLockLwMutex,
                    mem,
                    cpu,
                );
                if !blocked {
                    cpu.write_gpr(reg::V0 as u8, ret as u32);
                }
                yield_now = blocked;
            }
            KernelUnlockLwMutex => {
                let (ret, switched) = self.threads.unlock_lw_mutex(a0, a1 as i32, mem, cpu);
                if !switched {
                    cpu.write_gpr(reg::V0 as u8, ret as u32);
                }
                yield_now = switched;
            }
            KernelDeleteLwMutex => {
                let ret = self.threads.delete_lw_mutex(a0);
                cpu.write_gpr(reg::V0 as u8, ret as u32);
            }
            KernelCreateCallback => {
                let name = mem.read_cstr(a0, 64);
                let uid = self.threads.create_callback(&name, a1, a2);
                cpu.write_gpr(reg::V0 as u8, uid as u32);
            }
            KernelCheckCallback => {
                let (ran, jumped) = self.threads.check_callback(cpu);
                if !jumped {
                    cpu.write_gpr(reg::V0 as u8, ran as u32);
                }
                yield_now = jumped;
            }
            KernelNotifyCallback => {
                let ret = self.threads.notify_callback(a0 as i32, a1 as i32);
                cpu.write_gpr(reg::V0 as u8, ret as u32);
            }
            KernelSetAlarm => {
                let uid = self.threads.set_alarm(a0, a1, a2);
                cpu.write_gpr(reg::V0 as u8, uid as u32);
            }
            KernelCancelAlarm => {
                let ret = self.threads.cancel_alarm(a0 as i32);
                cpu.write_gpr(reg::V0 as u8, ret as u32);
            }
            KernelGetSystemTimeLow => {
                cpu.write_gpr(reg::V0 as u8, self.threads.system_time_us as u32);
            }
            KernelGetSystemTimeWide => {
                let us = self.threads.system_time_us;
                cpu.write_gpr(reg::V0 as u8, us as u32);
                cpu.write_gpr(reg::V1 as u8, (us >> 32) as u32);
            }
            KernelGetSystemTime => {
                let us = self.threads.system_time_us;
                if a0 != 0 {
                    mem.write32(a0, us as u32);
                    mem.write32(a0.wrapping_add(4), (us >> 32) as u32);
                }
                cpu.write_gpr(reg::V0 as u8, 0);
            }
            KernelUSec2SysClock => {
                if a1 != 0 {
                    mem.write32(a1, a0);
                    mem.write32(a1.wrapping_add(4), 0);
                }
                cpu.write_gpr(reg::V0 as u8, 0);
            }
            KernelSysClock2USec => {
                if a0 != 0 {
                    let lo = mem.read32(a0);
                    let hi = mem.read32(a0.wrapping_add(4));
                    let total = u64::from(lo) | (u64::from(hi) << 32);
                    if a1 != 0 {
                        mem.write32(a1, (total / 1_000_000) as u32);
                    }
                    if a2 != 0 {
                        mem.write32(a2, (total % 1_000_000) as u32);
                    }
                }
                cpu.write_gpr(reg::V0 as u8, 0);
            }
            KernelLibcTime => {
                let secs =
                    (PSP_UNIX_BASE_EPOCH_SECS + self.threads.system_time_us / 1_000_000) as u32;
                if a0 != 0 {
                    mem.write32(a0, secs);
                }
                cpu.write_gpr(reg::V0 as u8, secs);
            }
            KernelLibcClock => {
                cpu.write_gpr(reg::V0 as u8, self.threads.system_time_us as u32);
            }
            KernelLibcGettimeofday => {
                if a0 != 0 {
                    let secs =
                        (PSP_UNIX_BASE_EPOCH_SECS + self.threads.system_time_us / 1_000_000) as u32;
                    let usec = (self.threads.system_time_us % 1_000_000) as u32;
                    mem.write32(a0, secs);
                    mem.write32(a0.wrapping_add(4), usec);
                }
                cpu.write_gpr(reg::V0 as u8, 0);
            }
            KernelReferSemaStatus => {
                let ret = self.threads.refer_sema_status(a0 as i32, a1, mem);
                cpu.write_gpr(reg::V0 as u8, ret as u32);
            }
            KernelReferEventFlagStatus => {
                let ret = self.threads.refer_event_flag_status(a0 as i32, a1, mem);
                cpu.write_gpr(reg::V0 as u8, ret as u32);
            }
            KernelGetThreadmanIdList => {
                let ret = self
                    .threads
                    .get_threadman_id_list(a0, a1, a2 as i32, a3, mem);
                cpu.write_gpr(reg::V0 as u8, ret as u32);
            }
            KernelPrintf => {
                if a0 != 0 {
                    let msg = mem.read_cstr(a0, 256);
                    let raw = msg.as_bytes();
                    if self.io.stdout_log.len() < 64 * 1024 {
                        let take = raw.len().min(64 * 1024 - self.io.stdout_log.len());
                        self.io.stdout_log.extend_from_slice(&raw[..take]);
                    }
                }
                cpu.write_gpr(reg::V0 as u8, 0);
            }
            KernelSetCompiledSdkVersion => {
                self.sysmem.compiled_sdk_version = a0;
                cpu.write_gpr(reg::V0 as u8, 0);
            }
            KernelGetCompiledSdkVersion => {
                cpu.write_gpr(reg::V0 as u8, self.sysmem.compiled_sdk_version);
            }
            KernelVolatileMemLock | KernelVolatileMemTryLock => {
                match self
                    .sysmem
                    .volatile_mem_lock(a0 as i32, id == KernelVolatileMemTryLock)
                {
                    Ok((addr, size)) => {
                        if a1 != 0 {
                            mem.write32(a1, addr);
                        }
                        if a2 != 0 {
                            mem.write32(a2, size);
                        }
                        cpu.write_gpr(reg::V0 as u8, 0);
                    }
                    Err(e) => cpu.write_gpr(reg::V0 as u8, e as u32),
                }
            }
            KernelVolatileMemUnlock => {
                let ret = self.sysmem.volatile_mem_unlock(a0 as i32);
                cpu.write_gpr(reg::V0 as u8, ret as u32);
            }

            // ================= SysMemUserForUser / LoadExec / Cache =================
            KernelAllocPartitionMemory => {
                let name = mem.read_cstr(a1, 64);
                let uid = self
                    .sysmem
                    .alloc_partition_memory(a0 as i32, &name, a2 as i32, a3, t0);
                cpu.write_gpr(reg::V0 as u8, uid as u32);
            }
            KernelFreePartitionMemory => {
                let ret = self.sysmem.free_partition_memory(a0 as i32);
                cpu.write_gpr(reg::V0 as u8, ret as u32);
            }
            KernelGetBlockHeadAddr => {
                let addr = self.sysmem.get_block_head_addr(a0 as i32);
                cpu.write_gpr(reg::V0 as u8, addr);
            }
            KernelMaxFreeMemSize => {
                cpu.write_gpr(reg::V0 as u8, self.sysmem.max_free_mem_size());
            }
            KernelTotalFreeMemSize => {
                cpu.write_gpr(reg::V0 as u8, self.sysmem.total_free_mem_size());
            }
            KernelDevkitVersion => {
                cpu.write_gpr(reg::V0 as u8, PSP_DEVKIT_VERSION);
            }
            KernelExitGame => {
                self.sysmem.exit_requested = true;
                cpu.halted = true;
                cpu.write_gpr(reg::V0 as u8, 0);
                yield_now = true;
            }
            KernelRegisterExitCallback => {
                self.sysmem.exit_callback_id = Some(a0 as i32);
                cpu.write_gpr(reg::V0 as u8, 0);
            }
            KernelDcacheWritebackAll
            | KernelDcacheWritebackInvalidateAll
            | KernelDcacheWritebackRange
            | KernelDcacheWritebackInvalidateRange
            | KernelDcacheInvalidateRange => {
                cpu.write_gpr(reg::V0 as u8, 0);
            }
            KernelIcacheInvalidateAll | KernelIcacheInvalidateRange => {
                mem.full_icache_dirty = true;
                cpu.icache_epoch = cpu.icache_epoch.wrapping_add(1);
                cpu.write_gpr(reg::V0 as u8, 0);
            }
            KernelCpuSuspendIntr => {
                let prev = u32::from(self.threads.cpu_intr_enabled);
                self.threads.cpu_intr_enabled = false;
                cpu.write_gpr(reg::V0 as u8, prev);
            }
            KernelCpuResumeIntr => {
                self.threads.cpu_intr_enabled = a0 != 0;
                cpu.write_gpr(reg::V0 as u8, 0);
            }
            KernelMemcpy => {
                let len = (a2 as usize).min(64 * 1024 * 1024);
                if wasmulator_psp_ge::is_edram_addr(a1) && ge.edram_sync_dirty {
                    ge.flush_sw_to_edram(mem);
                }
                mem.copy_bytes(a0, a1, len);
                let cycles = ((len as u64) / 2).max(32);
                if self.charge_hle_cycles(cycles) {
                    yield_now = true;
                }
                cpu.write_gpr(reg::V0 as u8, a0);
            }
            KernelMemset => {
                let len = (a2 as usize).min(64 * 1024 * 1024);
                mem.fill_bytes(a0, (a1 & 0xFF) as u8, len);
                let cycles = ((len as u64) / 4).max(16);
                if self.charge_hle_cycles(cycles) {
                    yield_now = true;
                }
                cpu.write_gpr(reg::V0 as u8, a0);
            }
            DmacMemcpy => {
                let len = (a2 as usize).min(64 * 1024 * 1024);
                if wasmulator_psp_ge::is_edram_addr(a1) && ge.edram_sync_dirty {
                    ge.flush_sw_to_edram(mem);
                }
                mem.copy_bytes(a0, a1, len);
                let cycles = ((len as u64) / 2).max(64);
                if self.charge_hle_cycles(cycles) {
                    yield_now = true;
                }
                cpu.write_gpr(reg::V0 as u8, 0);
            }
            KernelStdin => {
                cpu.write_gpr(reg::V0 as u8, 0);
            }
            KernelStdout => {
                cpu.write_gpr(reg::V0 as u8, 1);
            }
            KernelStderr => {
                cpu.write_gpr(reg::V0 as u8, 2);
            }
            KernelSelfStopUnloadModule => {
                self.sysmem.exit_requested = true;
                cpu.halted = true;
                cpu.write_gpr(reg::V0 as u8, 0);
                yield_now = true;
            }

            // ================= IoFileMgrForUser & sceUmdUser =================
            IoOpen => {
                let path = mem.read_cstr(a0, 256);
                let fd = self.io.io_open(&path, a1, umd);
                cpu.write_gpr(reg::V0 as u8, fd as u32);
            }
            IoClose => {
                let ret = self.io.io_close(a0 as i32);
                cpu.write_gpr(reg::V0 as u8, ret as u32);
            }
            IoRead => {
                let n = self.io.io_read(a0 as i32, a1, a2, mem, umd);
                cpu.write_gpr(reg::V0 as u8, n as u32);
            }
            IoWrite => {
                let n = self.io.io_write(a0 as i32, a1, a2, mem);
                cpu.write_gpr(reg::V0 as u8, n as u32);
            }
            IoLseek => {
                let off64 = (u64::from(a2) | (u64::from(a3) << 32)) as i64;
                let res = self.io.io_lseek(a0 as i32, off64, t0 as i32);
                cpu.write_gpr(reg::V0 as u8, res as u32);
                cpu.write_gpr(reg::V1 as u8, (res >> 32) as u32);
            }
            IoLseek32 => {
                let res = self.io.io_lseek(a0 as i32, i64::from(a1 as i32), a2 as i32);
                cpu.write_gpr(reg::V0 as u8, res as u32);
            }
            IoGetstat => {
                let path = mem.read_cstr(a0, 256);
                let ret = self.io.io_getstat(&path, a1, mem, umd);
                cpu.write_gpr(reg::V0 as u8, ret as u32);
            }
            IoDopen => {
                let path = mem.read_cstr(a0, 256);
                let dd = self.io.io_dopen(&path, umd);
                cpu.write_gpr(reg::V0 as u8, dd as u32);
            }
            IoDread => {
                let ret = self.io.io_dread(a0 as i32, a1, mem);
                cpu.write_gpr(reg::V0 as u8, ret as u32);
            }
            IoDclose => {
                let ret = self.io.io_dclose(a0 as i32);
                cpu.write_gpr(reg::V0 as u8, ret as u32);
            }
            IoMkdir => {
                let path = mem.read_cstr(a0, 256);
                let ret = self.io.io_mkdir(&path);
                cpu.write_gpr(reg::V0 as u8, ret as u32);
            }
            IoRmdir => {
                let path = mem.read_cstr(a0, 256);
                let ret = self.io.io_rmdir(&path);
                cpu.write_gpr(reg::V0 as u8, ret as u32);
            }
            IoRemove => {
                let path = mem.read_cstr(a0, 256);
                let ret = self.io.io_remove(&path);
                cpu.write_gpr(reg::V0 as u8, ret as u32);
            }
            IoRename => {
                let old_p = mem.read_cstr(a0, 256);
                let new_p = mem.read_cstr(a1, 256);
                let ret = self.io.io_rename(&old_p, &new_p);
                cpu.write_gpr(reg::V0 as u8, ret as u32);
            }
            IoChdir => {
                let path = mem.read_cstr(a0, 256);
                let ret = self.io.io_chdir(&path);
                cpu.write_gpr(reg::V0 as u8, ret as u32);
            }
            IoDevctl => {
                // Handle Memory Stick free space query (`0x0242_5818`) cleanly!
                if a1 == 0x0242_5818 && a2 != 0 {
                    let info_ptr = mem.read32(a2);
                    if info_ptr != 0 {
                        mem.write32(info_ptr, 65_536); // maxClusters
                        mem.write32(info_ptr.wrapping_add(4), 60_000); // freeClusters
                        mem.write32(info_ptr.wrapping_add(8), 60_000); // maxSectors
                        mem.write32(info_ptr.wrapping_add(12), 512); // sectorSize
                        mem.write32(info_ptr.wrapping_add(16), 32); // sectorCount
                    }
                }
                cpu.write_gpr(reg::V0 as u8, 0);
            }
            IoIoctl | IoSync => {
                cpu.write_gpr(reg::V0 as u8, 0);
            }
            IoOpenAsync => {
                let path = mem.read_cstr(a0, 256);
                let fd = self.io.io_open_async(&path, a1, umd);
                cpu.write_gpr(reg::V0 as u8, fd as u32);
            }
            IoReadAsync => {
                let ret = self.io.io_read_async(a0 as i32, a1, a2, mem, umd);
                cpu.write_gpr(reg::V0 as u8, ret as u32);
            }
            IoWriteAsync => {
                let ret = self.io.io_write_async(a0 as i32, a1, a2, mem);
                cpu.write_gpr(reg::V0 as u8, ret as u32);
            }
            IoCloseAsync => {
                let ret = self.io.io_close_async(a0 as i32);
                cpu.write_gpr(reg::V0 as u8, ret as u32);
            }
            IoLseekAsync => {
                let off64 = (u64::from(a2) | (u64::from(a3) << 32)) as i64;
                let ret = self.io.io_lseek_async(a0 as i32, off64, t0 as i32);
                cpu.write_gpr(reg::V0 as u8, ret as u32);
            }
            IoLseek32Async => {
                let ret = self
                    .io
                    .io_lseek_async(a0 as i32, i64::from(a1 as i32), a2 as i32);
                cpu.write_gpr(reg::V0 as u8, ret as u32);
            }
            IoWaitAsync | IoWaitAsyncCB | IoPollAsync => {
                if id == IoWaitAsyncCB {
                    let (_, ran_cb) = self.threads.check_callback(cpu);
                    if ran_cb {
                        self.should_yield = true;
                        return SyscallAction::Yield;
                    }
                }
                let ret = self.io.io_wait_async(a0 as i32, a1, mem);
                cpu.write_gpr(reg::V0 as u8, ret as u32);
            }
            IoChangeAsyncPriority => {
                let ret = self.io.io_change_async_priority(a0 as i32, a1 as i32);
                cpu.write_gpr(reg::V0 as u8, ret as u32);
            }
            IoSetAsyncCallback => {
                let ret = self.io.io_set_async_callback(a0 as i32, a1 as i32, a2);
                cpu.write_gpr(reg::V0 as u8, ret as u32);
            }
            UmdCheckMedium => {
                cpu.write_gpr(reg::V0 as u8, u32::from(umd.is_some()));
            }
            UmdActivate => {
                self.io.umd_activated = true;
                if let Some(cbid) = self.io.umd_callback_id {
                    let stat = self.io.umd_drive_stat(umd.is_some()) as i32;
                    let _ = self.threads.notify_callback(cbid, stat);
                }
                cpu.write_gpr(reg::V0 as u8, 0);
            }
            UmdDeactivate => {
                self.io.umd_activated = false;
                cpu.write_gpr(reg::V0 as u8, 0);
            }
            UmdWaitDriveStat | UmdWaitDriveStatCB | UmdWaitDriveStatWithTimer => {
                self.io.umd_activated = true;
                cpu.write_gpr(reg::V0 as u8, 0);
            }
            UmdCancelWaitDriveStat | UmdGetErrorStat => {
                cpu.write_gpr(reg::V0 as u8, 0);
            }
            UmdGetDriveStat => {
                cpu.write_gpr(reg::V0 as u8, self.io.umd_drive_stat(umd.is_some()));
            }
            UmdRegisterUMDCallback => {
                self.io.umd_callback_id = Some(a0 as i32);
                let stat = self.io.umd_drive_stat(umd.is_some()) as i32;
                let _ = self.threads.notify_callback(a0 as i32, stat);
                cpu.write_gpr(reg::V0 as u8, 0);
            }
            UmdUnRegisterUMDCallback => {
                self.io.umd_callback_id = None;
                cpu.write_gpr(reg::V0 as u8, 0);
            }
            UmdGetDiscInfo => {
                if a0 != 0 {
                    mem.write32(a0, 8);
                    mem.write32(a0.wrapping_add(4), 0x10); // PSP_UMD_TYPE_GAME
                }
                cpu.write_gpr(reg::V0 as u8, 0);
            }

            // ================= sceDisplay & sceGe_user =================
            DisplaySetMode => {
                let ret = self.display.set_mode(a0 as i32, a1, a2);
                cpu.write_gpr(reg::V0 as u8, ret as u32);
            }
            DisplaySetFrameBuf => {
                let ret = self.display.set_frame_buf(a0, a1, a2, a3, ge);
                cpu.write_gpr(reg::V0 as u8, ret as u32);
            }
            DisplayGetFrameBuf => {
                if a0 != 0 {
                    mem.write32(a0, self.display.fb_top_addr);
                }
                if a1 != 0 {
                    mem.write32(a1, self.display.fb_stride);
                }
                if a2 != 0 {
                    mem.write32(a2, self.display.fb_pixel_format);
                }
                cpu.write_gpr(reg::V0 as u8, 0);
            }
            DisplayWaitVblank
            | DisplayWaitVblankCB
            | DisplayWaitVblankStart
            | DisplayWaitVblankStartCB => {
                let check_cb = matches!(id, DisplayWaitVblankCB | DisplayWaitVblankStartCB);
                if check_cb {
                    let (_, ran_cb) = self.threads.check_callback(cpu);
                    if ran_cb {
                        self.should_yield = true;
                        return SyscallAction::Yield;
                    }
                }
                let target_vcount = self.display.vcount.saturating_add(1);
                self.threads.wait_current_thread(
                    WaitReason::Vblank { target_vcount },
                    check_cb,
                    cpu,
                );
                yield_now = true;
            }
            DisplayGetVcount => {
                cpu.write_gpr(reg::V0 as u8, self.display.vcount as u32);
            }
            DisplayIsVblank => {
                cpu.write_gpr(reg::V0 as u8, u32::from(self.display.in_vblank));
            }
            GeEdramGetAddr => {
                cpu.write_gpr(reg::V0 as u8, EDRAM_BASE);
            }
            GeEdramGetSize => {
                cpu.write_gpr(reg::V0 as u8, EDRAM_BYTES as u32);
            }
            GeListEnQueue | GeListEnQueueHead => {
                let qid =
                    self.display
                        .ge_enqueue(a0, a1, a2 as i32, id == GeListEnQueueHead, mem, ge);
                let cycles = DisplayGeState::estimate_ge_cycles(ge.last_step_metrics());
                if self.charge_hle_cycles(cycles) {
                    yield_now = true;
                }
                cpu.write_gpr(reg::V0 as u8, qid as u32);
            }
            GeListDeQueue => {
                let ret = self.display.ge_dequeue(a0 as i32);
                cpu.write_gpr(reg::V0 as u8, ret as u32);
            }
            GeListUpdateStallAddr => {
                let ret = self.display.ge_update_stall(a0 as i32, a1, mem, ge);
                let cycles = DisplayGeState::estimate_ge_cycles(ge.last_step_metrics());
                if self.charge_hle_cycles(cycles) {
                    yield_now = true;
                }
                cpu.write_gpr(reg::V0 as u8, ret as u32);
            }
            GeListSync => {
                let st = self.display.ge_list_sync(a0 as i32);
                cpu.write_gpr(reg::V0 as u8, st as u32);
            }
            GeDrawSync => {
                let st = self.display.ge_draw_sync();
                cpu.write_gpr(reg::V0 as u8, st as u32);
            }
            GeSetCallback => {
                let id = self.display.ge_set_callback(a0, mem);
                cpu.write_gpr(reg::V0 as u8, id as u32);
            }
            GeUnsetCallback => {
                let ret = self.display.ge_unset_callback(a0 as i32);
                cpu.write_gpr(reg::V0 as u8, ret as u32);
            }
            GeSaveContext => {
                let ret = self.display.ge_save_context(a0, mem, ge);
                cpu.write_gpr(reg::V0 as u8, ret as u32);
            }
            GeRestoreContext => {
                let ret = self.display.ge_restore_context(a0, mem, ge);
                cpu.write_gpr(reg::V0 as u8, ret as u32);
            }
            GeGetCmd => {
                let val = if a0 < 256 {
                    let op = a0 as u8;
                    (u32::from(op) << 24) | (ge.state.cmd_reg(op) & 0x00FF_FFFF)
                } else {
                    0x8000_0107 // SCE_KERNEL_ERROR_INVALID_INDEX
                };
                cpu.write_gpr(reg::V0 as u8, val);
            }

            // ================= sceCtrl =================
            CtrlSetSamplingCycle => {
                let prev = self.ctrl.sampling_cycle;
                self.ctrl.sampling_cycle = a0;
                cpu.write_gpr(reg::V0 as u8, prev);
            }
            CtrlSetSamplingMode => {
                let prev = self.ctrl.sampling_mode;
                self.ctrl.sampling_mode = a0 & 1;
                cpu.write_gpr(reg::V0 as u8, prev);
            }
            CtrlReadBufferPositive | CtrlReadBufferNegative => {
                let positive = id == CtrlReadBufferPositive;
                let count = (a1 as usize).clamp(1, ctrl::CTRL_BUFFER_LEN);
                // Real PSP hardware blocks `sceCtrlReadBuffer*` until the next VBlank/sampling
                // period once the current frame's sample has already been consumed, preventing
                // busy-polling loops (e.g. `pspdx-demo`) from spinning at 333 MHz.
                if self.ctrl.last_read_vcount == Some(self.display.vcount) {
                    let target_vcount = self.display.vcount.saturating_add(1);
                    self.threads.wait_current_thread(
                        WaitReason::CtrlRead {
                            target_vcount,
                            dst_addr: a0,
                            count: count as u32,
                            positive,
                        },
                        false,
                        cpu,
                    );
                    yield_now = true;
                } else {
                    let written = self.ctrl.write_samples_to_mem(a0, count, positive, mem);
                    self.ctrl.last_read_vcount = Some(self.display.vcount);
                    cpu.write_gpr(reg::V0 as u8, written as u32);
                }
            }
            CtrlPeekBufferPositive | CtrlPeekBufferNegative => {
                let positive = id == CtrlPeekBufferPositive;
                let count = (a1 as usize).clamp(1, ctrl::CTRL_BUFFER_LEN);
                let written = self.ctrl.write_samples_to_mem(a0, count, positive, mem);
                cpu.write_gpr(reg::V0 as u8, written as u32);
            }
            CtrlReadLatch | CtrlPeekLatch => {
                let latch = self.ctrl.read_latch(id == CtrlReadLatch);
                if a0 != 0 {
                    mem.write32(a0, latch.ui_make);
                    mem.write32(a0.wrapping_add(4), latch.ui_break);
                    mem.write32(a0.wrapping_add(8), latch.ui_press);
                    mem.write32(a0.wrapping_add(12), latch.ui_release);
                }
                cpu.write_gpr(reg::V0 as u8, 1);
            }

            // ================= sceAudio & sceSasCore =================
            AudioChReserve => {
                let ret = self.audio_media.audio_ch_reserve(mixer, a0 as i32, a1, a2);
                cpu.write_gpr(reg::V0 as u8, ret as u32);
            }
            AudioChRelease => {
                let ret = self.audio_media.audio_ch_release(mixer, a0 as i32);
                cpu.write_gpr(reg::V0 as u8, ret as u32);
            }
            AudioOutput => {
                let res = self
                    .audio_media
                    .audio_output_panned(mixer, a0 as i32, a1 as i32, a1 as i32, a2, mem);
                cpu.write_gpr(reg::V0 as u8, res.unwrap_or_else(|e| e) as u32);
            }
            AudioOutputBlocking => {
                match self
                    .audio_media
                    .audio_output_panned(mixer, a0 as i32, a1 as i32, a1 as i32, a2, mem)
                {
                    Ok(q) => cpu.write_gpr(reg::V0 as u8, q as u32),
                    Err(audio_media::SCE_AUDIO_ERROR_OUTPUT_BUSY) => {
                        self.threads.wait_current_thread(
                            WaitReason::AudioDrain {
                                channel: a0 as i32,
                                buf_addr: a2,
                                left_vol: a1 as i32,
                                right_vol: a1 as i32,
                                is_src: false,
                            },
                            false,
                            cpu,
                        );
                        yield_now = true;
                    }
                    Err(e) => cpu.write_gpr(reg::V0 as u8, e as u32),
                }
            }
            AudioOutputPanned => {
                let res = self
                    .audio_media
                    .audio_output_panned(mixer, a0 as i32, a1 as i32, a2 as i32, a3, mem);
                cpu.write_gpr(reg::V0 as u8, res.unwrap_or_else(|e| e) as u32);
            }
            AudioOutputPannedBlocking => {
                match self
                    .audio_media
                    .audio_output_panned(mixer, a0 as i32, a1 as i32, a2 as i32, a3, mem)
                {
                    Ok(q) => cpu.write_gpr(reg::V0 as u8, q as u32),
                    Err(audio_media::SCE_AUDIO_ERROR_OUTPUT_BUSY) => {
                        self.threads.wait_current_thread(
                            WaitReason::AudioDrain {
                                channel: a0 as i32,
                                buf_addr: a3,
                                left_vol: a1 as i32,
                                right_vol: a2 as i32,
                                is_src: false,
                            },
                            false,
                            cpu,
                        );
                        yield_now = true;
                    }
                    Err(e) => cpu.write_gpr(reg::V0 as u8, e as u32),
                }
            }
            AudioSetChannelDataLen => {
                let ret = if (a0 as i32) < 0 {
                    audio_media::SCE_AUDIO_ERROR_INVALID_CH
                } else {
                    mixer
                        .set_channel_data_len(a0 as usize, a1)
                        .map(|()| 0)
                        .unwrap_or(audio_media::SCE_AUDIO_ERROR_INVALID_SIZE)
                };
                cpu.write_gpr(reg::V0 as u8, ret as u32);
            }
            AudioChangeChannelVolume => {
                let ret = if (a0 as i32) < 0 {
                    audio_media::SCE_AUDIO_ERROR_INVALID_CH
                } else {
                    mixer
                        .set_channel_volume(a0 as usize, a1 as i32, a2 as i32)
                        .map(|()| 0)
                        .unwrap_or(audio_media::SCE_AUDIO_ERROR_NOT_RESERVED)
                };
                cpu.write_gpr(reg::V0 as u8, ret as u32);
            }
            AudioChangeChannelConfig => {
                let ret = match AudioChannelFormat::from_psp_format(a1) {
                    Some(fmt) if (a0 as i32) >= 0 => mixer
                        .set_channel_format(a0 as usize, fmt)
                        .map(|()| 0)
                        .unwrap_or(audio_media::SCE_AUDIO_ERROR_NOT_RESERVED),
                    _ => audio_media::SCE_AUDIO_ERROR_INVALID_FORMAT,
                };
                cpu.write_gpr(reg::V0 as u8, ret as u32);
            }
            AudioGetChannelRestLen => {
                let ret = if (a0 as i32) < 0 {
                    audio_media::SCE_AUDIO_ERROR_INVALID_CH
                } else {
                    mixer
                        .get_channel_rest_len(a0 as usize)
                        .map(|n| n as i32)
                        .unwrap_or(audio_media::SCE_AUDIO_ERROR_NOT_RESERVED)
                };
                cpu.write_gpr(reg::V0 as u8, ret as u32);
            }
            AudioSRCChReserve => {
                let ret = mixer
                    .src_ch_reserve(a0, a1, a2 as u8)
                    .map(|()| 0)
                    .unwrap_or(audio_media::SCE_AUDIO_ERROR_INVALID_SIZE);
                cpu.write_gpr(reg::V0 as u8, ret as u32);
            }
            AudioSRCChRelease => {
                let ret = mixer
                    .src_ch_release()
                    .map(|()| 0)
                    .unwrap_or(audio_media::SCE_AUDIO_ERROR_NOT_RESERVED);
                cpu.write_gpr(reg::V0 as u8, ret as u32);
            }
            AudioSRCOutputBlocking => {
                match self.audio_media.audio_src_output(mixer, a0 as i32, a1, mem) {
                    Ok(q) => cpu.write_gpr(reg::V0 as u8, q as u32),
                    Err(audio_media::SCE_AUDIO_ERROR_OUTPUT_BUSY) => {
                        self.threads.wait_current_thread(
                            WaitReason::AudioDrain {
                                channel: -1,
                                buf_addr: a1,
                                left_vol: a0 as i32,
                                right_vol: a0 as i32,
                                is_src: true,
                            },
                            false,
                            cpu,
                        );
                        yield_now = true;
                    }
                    Err(e) => cpu.write_gpr(reg::V0 as u8, e as u32),
                }
            }

            // ---- sceSasCore ----
            SasInit => {
                let ret = self.audio_media.sas_init(sas, a0, a1, a3);
                cpu.write_gpr(reg::V0 as u8, ret as u32);
            }
            SasCore => {
                let ret = self.audio_media.sas_core_mix(sas, a1, None, mem);
                cpu.write_gpr(reg::V0 as u8, ret as u32);
            }
            SasCoreWithMix => {
                let ret = self
                    .audio_media
                    .sas_core_mix(sas, a1, Some((a2 as i32, a3 as i32)), mem);
                cpu.write_gpr(reg::V0 as u8, ret as u32);
            }
            SasSetVoice => {
                let ok = if a2 == 0 || a3 == 0 {
                    sas.clear_voice(a1 as usize)
                } else {
                    sas.set_voice_vag_guest(a1 as usize, a2, a3, t0 != 0)
                };
                cpu.write_gpr(reg::V0 as u8, if ok { 0 } else { u32::MAX });
            }
            SasSetVoicePCM => {
                let ok = sas.set_voice_pcm_guest(a1 as usize, a2, a3, t0, t0 != 0);
                cpu.write_gpr(reg::V0 as u8, if ok { 0 } else { u32::MAX });
            }
            SasSetNoise => {
                let ok = sas.set_voice_noise(a1 as usize, a2 as u8);
                cpu.write_gpr(reg::V0 as u8, if ok { 0 } else { u32::MAX });
            }
            SasSetVolume => {
                let ok = sas.set_volume(a1 as usize, a2 as i32, a3 as i32, t0 as i32, t1 as i32);
                cpu.write_gpr(reg::V0 as u8, if ok { 0 } else { u32::MAX });
            }
            SasSetPitch => {
                let ok = sas.set_pitch(a1 as usize, a2);
                cpu.write_gpr(reg::V0 as u8, if ok { 0 } else { u32::MAX });
            }
            SasSetADSR => {
                let ret = AudioMediaHleState::sas_set_adsr_rates(
                    sas,
                    a1 as usize,
                    a2,
                    a3 as i32,
                    t0 as i32,
                    t1 as i32,
                    t2 as i32,
                );
                cpu.write_gpr(reg::V0 as u8, ret as u32);
            }
            SasSetADSRmode => {
                let ret =
                    AudioMediaHleState::sas_set_adsr_mode(sas, a1 as usize, a2, a3, t0, t1, t2);
                cpu.write_gpr(reg::V0 as u8, ret as u32);
            }
            SasSetSimpleADSR => {
                let ok = sas.set_simple_adsr(a1 as usize, a2 as u16, a3 as u16);
                cpu.write_gpr(reg::V0 as u8, if ok { 0 } else { u32::MAX });
            }
            SasSetSL => {
                let ok = sas.set_sustain_level(a1 as usize, a2 as i32);
                cpu.write_gpr(reg::V0 as u8, if ok { 0 } else { u32::MAX });
            }
            SasSetKeyOn => {
                let ok = sas.set_key_on(a1 as usize);
                cpu.write_gpr(reg::V0 as u8, if ok { 0 } else { u32::MAX });
            }
            SasSetKeyOff => {
                let ok = sas.set_key_off(a1 as usize);
                cpu.write_gpr(reg::V0 as u8, if ok { 0 } else { u32::MAX });
            }
            SasSetPause => {
                sas.set_pause(a1, a2 != 0);
                cpu.write_gpr(reg::V0 as u8, 0);
            }
            SasSetOutputmode => {
                sas.set_output_mode(if a1 == 1 {
                    SasOutputMode::Mono
                } else {
                    SasOutputMode::Stereo
                });
                cpu.write_gpr(reg::V0 as u8, 0);
            }
            SasRevType => {
                let ret = AudioMediaHleState::sas_rev_type(sas, a1 as i32);
                cpu.write_gpr(reg::V0 as u8, ret as u32);
            }
            SasRevParam => {
                sas.set_reverb_param(a1 as u8, a2 as u8);
                cpu.write_gpr(reg::V0 as u8, 0);
            }
            SasRevDelay => {
                let fb = sas.reverb().feedback;
                sas.set_reverb_param(a1 as u8, fb);
                cpu.write_gpr(reg::V0 as u8, 0);
            }
            SasRevFeedback => {
                let dl = sas.reverb().delay;
                sas.set_reverb_param(dl, a1 as u8);
                cpu.write_gpr(reg::V0 as u8, 0);
            }
            SasRevVolume | SasRevEVOL => {
                sas.set_reverb_volume(a1 as i32, a2 as i32);
                cpu.write_gpr(reg::V0 as u8, 0);
            }
            SasRevVON => {
                sas.set_reverb_enable(a1 != 0, a2 != 0);
                cpu.write_gpr(reg::V0 as u8, 0);
            }
            SasGetEndFlag => {
                cpu.write_gpr(reg::V0 as u8, sas.end_flags());
            }
            SasGetPauseFlag => {
                cpu.write_gpr(reg::V0 as u8, sas.pause_flags());
            }
            SasGetEnvelopeHeight => {
                cpu.write_gpr(reg::V0 as u8, sas.envelope_height(a1 as usize) as u32);
            }
            SasGetAllEnvelopeHeights => {
                let mut heights = [0i32; 32];
                sas.all_envelope_heights(&mut heights);
                if a1 != 0 {
                    for (i, &h) in heights.iter().enumerate() {
                        mem.write32(a1.wrapping_add((i * 4) as u32), h as u32);
                    }
                }
                cpu.write_gpr(reg::V0 as u8, 0);
            }

            // ================= sceMpeg / sceAtrac3plus / sceMp3 =================
            MpegInit => {
                self.audio_media.mpeg.initialized = true;
                cpu.write_gpr(reg::V0 as u8, 0);
            }
            MpegFinish => {
                self.audio_media.mpeg.initialized = false;
                cpu.write_gpr(reg::V0 as u8, 0);
            }
            MpegQueryMemSize => {
                cpu.write_gpr(reg::V0 as u8, 0x1_0000);
            }
            MpegCreate => {
                self.audio_media.mpeg.mpeg_created = true;
                if a0 != 0 {
                    mem.write32(a0, 0x504D_4547);
                }
                cpu.write_gpr(reg::V0 as u8, 0);
            }
            MpegDelete => {
                self.audio_media.mpeg.mpeg_created = false;
                cpu.write_gpr(reg::V0 as u8, 0);
            }
            MpegQueryStreamOffset => {
                if a2 != 0 {
                    mem.write32(a2, 0x800);
                }
                cpu.write_gpr(reg::V0 as u8, 0);
            }
            MpegQueryStreamSize => {
                if a1 != 0 {
                    mem.write32(a1, 0x1_0000);
                }
                cpu.write_gpr(reg::V0 as u8, 0);
            }
            MpegRegistStream => {
                let sid = self.audio_media.mpeg.next_stream_id.wrapping_add(1);
                self.audio_media.mpeg.next_stream_id = sid;
                self.audio_media.mpeg.streams.push(sid);
                cpu.write_gpr(reg::V0 as u8, sid);
            }
            MpegUnRegistStream => {
                self.audio_media.mpeg.streams.retain(|&s| s != a1);
                cpu.write_gpr(reg::V0 as u8, 0);
            }
            MpegRingbufferQueryMemSize => {
                cpu.write_gpr(reg::V0 as u8, a0.saturating_mul(2048));
            }
            MpegRingbufferConstruct => {
                self.audio_media.mpeg.ringbuffer_packets = a1.max(1);
                self.audio_media.mpeg.ringbuffer_available = a1.max(1);
                cpu.write_gpr(reg::V0 as u8, 0);
            }
            MpegRingbufferDestruct => {
                self.audio_media.mpeg.ringbuffer_packets = 0;
                self.audio_media.mpeg.ringbuffer_available = 0;
                cpu.write_gpr(reg::V0 as u8, 0);
            }
            MpegRingbufferAvailableSize => {
                cpu.write_gpr(reg::V0 as u8, self.audio_media.mpeg.ringbuffer_available);
            }
            MpegRingbufferPut => {
                cpu.write_gpr(reg::V0 as u8, a1);
            }
            MpegInitAu => {
                cpu.write_gpr(reg::V0 as u8, 0);
            }
            MpegGetAvcAu => {
                cpu.write_gpr(reg::V0 as u8, 0);
            }
            MpegAvcDecode => {
                let ret = self.audio_media.mpeg_avc_decode(a3, a2, t0, mem);
                cpu.write_gpr(reg::V0 as u8, ret as u32);
            }
            MpegAvcDecodeMode => {
                if a1 != 0 {
                    self.audio_media.mpeg.pixel_mode = mem.read32(a1.wrapping_add(4));
                }
                cpu.write_gpr(reg::V0 as u8, 0);
            }
            MpegAvcDecodeStop => {
                if a3 != 0 {
                    mem.write32(a3, 0);
                }
                cpu.write_gpr(reg::V0 as u8, 0);
            }
            AtracSetDataAndGetID => {
                let id = self.audio_media.atrac_set_data_and_get_id(a0, a1, mem);
                cpu.write_gpr(reg::V0 as u8, id as u32);
            }
            AtracDecodeData => {
                let ret = self
                    .audio_media
                    .atrac_decode_data(a0 as i32, a1, a2, a3, t0, mem);
                cpu.write_gpr(reg::V0 as u8, ret as u32);
            }
            AtracReleaseAtracID => {
                let ret = self.audio_media.atrac_release(a0 as i32);
                cpu.write_gpr(reg::V0 as u8, ret as u32);
            }
            AtracSetLoopNum => {
                let ret = self.audio_media.atrac_set_loop_num(a0 as i32, a1 as i32);
                cpu.write_gpr(reg::V0 as u8, ret as u32);
            }
            AtracGetRemainFrame => {
                let ret = self.audio_media.atrac_get_remain_frame(a0 as i32, a1, mem);
                cpu.write_gpr(reg::V0 as u8, ret as u32);
            }
            AtracGetSoundSample => {
                if let Some(slot) = self
                    .audio_media
                    .atrac_slots
                    .iter()
                    .find(|s| s.id == a0 as i32)
                {
                    if a1 != 0 {
                        mem.write32(a1, slot.snap.info.total_samples);
                    }
                    if a2 != 0 {
                        mem.write32(
                            a2,
                            slot.snap
                                .info
                                .loop_point
                                .map_or(u32::MAX, |lp| lp.start_sample),
                        );
                    }
                    if a3 != 0 {
                        mem.write32(
                            a3,
                            slot.snap
                                .info
                                .loop_point
                                .map_or(u32::MAX, |lp| lp.end_sample),
                        );
                    }
                    cpu.write_gpr(reg::V0 as u8, 0);
                } else {
                    cpu.write_gpr(reg::V0 as u8, u32::MAX);
                }
            }
            AtracGetMaxSample => {
                if let Some(slot) = self
                    .audio_media
                    .atrac_slots
                    .iter()
                    .find(|s| s.id == a0 as i32)
                {
                    if a1 != 0 {
                        mem.write32(a1, slot.snap.info.samples_per_frame);
                    }
                    cpu.write_gpr(reg::V0 as u8, 0);
                } else {
                    cpu.write_gpr(reg::V0 as u8, u32::MAX);
                }
            }
            AtracGetNextSample => {
                if let Some(slot) = self
                    .audio_media
                    .atrac_slots
                    .iter()
                    .find(|s| s.id == a0 as i32)
                {
                    let next = if slot.snap.current_frame < slot.snap.info.total_frames {
                        slot.snap.info.samples_per_frame
                    } else {
                        0
                    };
                    if a1 != 0 {
                        mem.write32(a1, next);
                    }
                    cpu.write_gpr(reg::V0 as u8, 0);
                } else {
                    cpu.write_gpr(reg::V0 as u8, u32::MAX);
                }
            }
            AtracGetStreamDataInfo => {
                if a1 != 0 {
                    mem.write32(a1, 0);
                }
                if a2 != 0 {
                    mem.write32(a2, 0);
                }
                if a3 != 0 {
                    mem.write32(a3, 0);
                }
                cpu.write_gpr(reg::V0 as u8, 0);
            }
            AtracAddStreamData => {
                cpu.write_gpr(reg::V0 as u8, 0);
            }
            AtracResetPlayPosition => {
                let ret = self.audio_media.atrac_reset_play_position(a0 as i32, a1);
                cpu.write_gpr(reg::V0 as u8, ret as u32);
            }
            Mp3InitResource => {
                self.audio_media.mp3_resource_init = true;
                cpu.write_gpr(reg::V0 as u8, 0);
            }
            Mp3TermResource => {
                self.audio_media.mp3_resource_init = false;
                self.audio_media.mp3_slots.clear();
                cpu.write_gpr(reg::V0 as u8, 0);
            }
            Mp3ReserveMp3Handle => {
                let h = self.audio_media.mp3_reserve_handle(a0, mem);
                cpu.write_gpr(reg::V0 as u8, h as u32);
            }
            Mp3ReleaseMp3Handle => {
                let ret = self.audio_media.mp3_release_handle(a0 as i32);
                cpu.write_gpr(reg::V0 as u8, ret as u32);
            }
            Mp3Init => {
                let ret = self.audio_media.mp3_init(a0 as i32, mem);
                cpu.write_gpr(reg::V0 as u8, ret as u32);
            }
            Mp3Decode => {
                let n = self.audio_media.mp3_decode(a0 as i32, a1, mem);
                cpu.write_gpr(reg::V0 as u8, n as u32);
            }
            Mp3GetFrameNum => {
                let v = self
                    .audio_media
                    .mp3_slots
                    .iter()
                    .find(|s| s.handle == a0 as i32)
                    .map_or(-1, |s| s.snap.frames_decoded as i32);
                cpu.write_gpr(reg::V0 as u8, v as u32);
            }
            Mp3GetSamplingRate => {
                let v = self
                    .audio_media
                    .mp3_slots
                    .iter()
                    .find(|s| s.handle == a0 as i32)
                    .and_then(|s| s.snap.last_header.map(|h| h.sample_rate as i32))
                    .unwrap_or(44_100);
                cpu.write_gpr(reg::V0 as u8, v as u32);
            }
            Mp3GetBitRate => {
                let v = self
                    .audio_media
                    .mp3_slots
                    .iter()
                    .find(|s| s.handle == a0 as i32)
                    .and_then(|s| s.snap.last_header.map(|h| h.bitrate_kbps as i32))
                    .unwrap_or(128);
                cpu.write_gpr(reg::V0 as u8, v as u32);
            }
            Mp3GetMp3ChannelNum => {
                let v = self
                    .audio_media
                    .mp3_slots
                    .iter()
                    .find(|s| s.handle == a0 as i32)
                    .and_then(|s| {
                        s.snap
                            .last_header
                            .map(|h| i32::from(h.channel_mode.channels()))
                    })
                    .unwrap_or(2);
                cpu.write_gpr(reg::V0 as u8, v as u32);
            }
            Mp3CheckStreamDataNeeded => {
                let needed = self
                    .audio_media
                    .mp3_slots
                    .iter()
                    .find(|s| s.handle == a0 as i32)
                    .is_some_and(|s| s.stream_pos >= s.stream_valid_bytes);
                cpu.write_gpr(reg::V0 as u8, u32::from(needed));
            }
            Mp3NotifyAddStreamData => {
                if let Some(slot) = self
                    .audio_media
                    .mp3_slots
                    .iter_mut()
                    .find(|s| s.handle == a0 as i32)
                {
                    slot.stream_valid_bytes = slot.stream_valid_bytes.saturating_add(a1);
                }
                cpu.write_gpr(reg::V0 as u8, 0);
            }
            Mp3SetLoopNum => {
                if let Some(slot) = self
                    .audio_media
                    .mp3_slots
                    .iter_mut()
                    .find(|s| s.handle == a0 as i32)
                {
                    slot.loop_num = a1 as i32;
                }
                cpu.write_gpr(reg::V0 as u8, 0);
            }
            Mp3ResetPlayPosition => {
                if let Some(slot) = self
                    .audio_media
                    .mp3_slots
                    .iter_mut()
                    .find(|s| s.handle == a0 as i32)
                {
                    slot.stream_pos = a1;
                }
                cpu.write_gpr(reg::V0 as u8, 0);
            }
            Mp3GetSumDecodedSample => {
                let v = self
                    .audio_media
                    .mp3_slots
                    .iter()
                    .find(|s| s.handle == a0 as i32)
                    .map_or(0, |s| s.snap.total_samples_decoded as u32);
                cpu.write_gpr(reg::V0 as u8, v);
            }

            // ================= sceRtc / scePower / sceUtility / sceFont =================
            RtcGetTickResolution => {
                cpu.write_gpr(reg::V0 as u8, 1_000_000);
            }
            RtcGetCurrentTick => {
                let tick = PSP_RTC_BASE_EPOCH_US.saturating_add(self.threads.system_time_us);
                if a0 != 0 {
                    mem.write32(a0, tick as u32);
                    mem.write32(a0.wrapping_add(4), (tick >> 32) as u32);
                }
                cpu.write_gpr(reg::V0 as u8, 0);
            }
            RtcGetCurrentClock | RtcGetCurrentClockLocalTime => {
                SysNetHleState::write_psp_datetime(mem, a0, self.threads.system_time_us);
                cpu.write_gpr(reg::V0 as u8, 0);
            }
            RtcGetTick => {
                let tick = PSP_RTC_BASE_EPOCH_US.saturating_add(self.threads.system_time_us);
                if a1 != 0 {
                    mem.write32(a1, tick as u32);
                    mem.write32(a1.wrapping_add(4), (tick >> 32) as u32);
                }
                cpu.write_gpr(reg::V0 as u8, 0);
            }
            RtcSetTick => {
                let tick = if a1 != 0 {
                    u64::from(mem.read32(a1)) | (u64::from(mem.read32(a1.wrapping_add(4))) << 32)
                } else {
                    PSP_RTC_BASE_EPOCH_US
                };
                SysNetHleState::write_psp_datetime(
                    mem,
                    a0,
                    tick.saturating_sub(PSP_RTC_BASE_EPOCH_US),
                );
                cpu.write_gpr(reg::V0 as u8, 0);
            }
            RtcConvertUtcToLocalTime => {
                if a0 != 0 && a1 != 0 {
                    let lo = mem.read32(a0);
                    let hi = mem.read32(a0.wrapping_add(4));
                    mem.write32(a1, lo);
                    mem.write32(a1.wrapping_add(4), hi);
                }
                cpu.write_gpr(reg::V0 as u8, 0);
            }
            PowerGetBatteryLifePercent => {
                cpu.write_gpr(reg::V0 as u8, self.sys_net.battery_percent as u32);
            }
            PowerGetCpuClockFrequency | PowerGetCpuClockFrequencyInt => {
                cpu.write_gpr(reg::V0 as u8, self.sys_net.cpu_freq_mhz);
            }
            PowerGetBusClockFrequency | PowerGetBusClockFrequencyInt => {
                cpu.write_gpr(reg::V0 as u8, self.sys_net.bus_freq_mhz);
            }
            PowerGetPllClockFrequency => {
                cpu.write_gpr(reg::V0 as u8, self.sys_net.pll_freq_mhz);
            }
            PowerSetClockFrequency => {
                let ret = self.sys_net.power_set_clock_freq(a0, a1, a2);
                cpu.write_gpr(reg::V0 as u8, ret as u32);
            }
            PowerIsBatteryExist | PowerIsPowerOnline => {
                cpu.write_gpr(reg::V0 as u8, 1);
            }
            PowerRegisterCallback => {
                let slot = if (a0 as i32) < 0 {
                    self.sys_net.power_callbacks.len() as i32
                } else {
                    a0 as i32
                };
                self.sys_net.power_callbacks.push((slot, a1 as i32));
                cpu.write_gpr(reg::V0 as u8, slot as u32);
            }
            PowerUnregisterCallback => {
                self.sys_net
                    .power_callbacks
                    .retain(|&(s, _)| s != a0 as i32);
                cpu.write_gpr(reg::V0 as u8, 0);
            }
            UtilitySavedataInitStart => {
                let ret = self.sys_net.utility_savedata_init(a0, mem, &self.io);
                cpu.write_gpr(reg::V0 as u8, ret as u32);
            }
            UtilityMsgDialogInitStart => {
                let ret = self.sys_net.utility_msgdialog_init(a0, mem);
                cpu.write_gpr(reg::V0 as u8, ret as u32);
            }
            UtilityOskInitStart => {
                let ret = self.sys_net.utility_osk_init(a0, mem);
                cpu.write_gpr(reg::V0 as u8, ret as u32);
            }
            UtilitySavedataGetStatus | UtilityMsgDialogGetStatus | UtilityOskGetStatus => {
                let st = self.sys_net.utility_get_status();
                cpu.write_gpr(reg::V0 as u8, st as u32);
            }
            UtilitySavedataUpdate | UtilityMsgDialogUpdate | UtilityOskUpdate => {
                let ret = self.sys_net.utility_update(mem, &mut self.io, config);
                cpu.write_gpr(reg::V0 as u8, ret as u32);
            }
            UtilitySavedataShutdownStart
            | UtilityMsgDialogShutdownStart
            | UtilityOskShutdownStart => {
                let ret = self.sys_net.utility_shutdown_start();
                cpu.write_gpr(reg::V0 as u8, ret as u32);
            }
            UtilityMsgDialogAbort => {
                self.sys_net.utility.status = PSP_UTILITY_DIALOG_QUIT;
                cpu.write_gpr(reg::V0 as u8, 0);
            }
            UtilityGetSystemParamInt => {
                let val: u32 = match a0 {
                    8 => 1, // PSP_SYSTEMPARAM_ID_INT_LANGUAGE = English
                    9 => 1, // PSP_SYSTEMPARAM_ID_INT_UNKNOWN / Cross confirm
                    _ => 0,
                };
                if a1 != 0 {
                    mem.write32(a1, val);
                }
                cpu.write_gpr(reg::V0 as u8, 0);
            }
            UtilityGetSystemParamString => {
                if a1 != 0 {
                    let cap = (a2 as usize).max(1);
                    mem.write_cstr(a1, cap, "wasmulator");
                }
                cpu.write_gpr(reg::V0 as u8, 0);
            }
            UtilityLoadModule | UtilityUnloadModule => {
                cpu.write_gpr(reg::V0 as u8, 0);
            }
            FontNewLib => {
                self.sys_net.font_lib_handle = 0x1F00;
                if a1 != 0 {
                    mem.write32(a1, 0);
                }
                cpu.write_gpr(reg::V0 as u8, self.sys_net.font_lib_handle);
            }
            FontDoneLib => {
                self.sys_net.font_handles.clear();
                self.sys_net.font_lib_handle = 0;
                cpu.write_gpr(reg::V0 as u8, 0);
            }
            FontGetNumFontList => {
                if a1 != 0 {
                    mem.write32(a1, 0);
                }
                cpu.write_gpr(reg::V0 as u8, 1);
            }
            FontGetFontList => {
                if a1 != 0 && a2 > 0 {
                    mem.write_cstr(a1.wrapping_add(72), 64, "OpenFallback");
                }
                cpu.write_gpr(reg::V0 as u8, 0);
            }
            FontFindOptimumFont => {
                if a2 != 0 {
                    mem.write32(a2, 0);
                }
                cpu.write_gpr(reg::V0 as u8, 0);
            }
            FontOpen | FontOpenUserMemory => {
                let h = self.sys_net.font_open(has_byo_font);
                if a3 != 0 {
                    mem.write32(a3, 0);
                }
                cpu.write_gpr(reg::V0 as u8, h);
            }
            FontClose => {
                let ret = self.sys_net.font_close(a0);
                cpu.write_gpr(reg::V0 as u8, ret as u32);
            }
            FontGetFontInfo => {
                if a1 != 0 {
                    mem.write32(a1, 8.0f32.to_bits()); // maxGlyphWidthF
                    mem.write32(a1.wrapping_add(4), 8.0f32.to_bits()); // maxGlyphHeightF
                    mem.write32(a1.wrapping_add(8), 7.0f32.to_bits()); // ascender
                    mem.write32(a1.wrapping_add(12), (-1.0f32).to_bits()); // descender
                }
                cpu.write_gpr(reg::V0 as u8, 0);
            }
            FontGetCharInfo => {
                if a2 != 0 {
                    // FontCharInfo: bitmapWidth=8, bitmapHeight=8, left=0, top=7, advanceH=8<<6
                    mem.write32(a2, 8);
                    mem.write32(a2.wrapping_add(4), 8);
                    mem.write32(a2.wrapping_add(8), 0);
                    mem.write32(a2.wrapping_add(12), 7);
                    mem.write32(a2.wrapping_add(16), 8 << 6);
                    mem.write32(a2.wrapping_add(20), 8 << 6);
                }
                cpu.write_gpr(reg::V0 as u8, 0);
            }
            FontGetCharImageRect => {
                if a2 != 0 {
                    mem.write16(a2, 8);
                    mem.write16(a2.wrapping_add(2), 8);
                }
                cpu.write_gpr(reg::V0 as u8, 0);
            }
            FontGetCharGlyphImage => {
                let ret = self.sys_net.font_render_glyph(a1 as u16, a2, mem);
                cpu.write_gpr(reg::V0 as u8, ret as u32);
            }

            // ================= Local Loopback Network Stubs =================
            NetInit => {
                self.sys_net.net_inited = true;
                cpu.write_gpr(reg::V0 as u8, 0);
            }
            NetTerm => {
                self.sys_net.net_inited = false;
                cpu.write_gpr(reg::V0 as u8, 0);
            }
            NetGetLocalEtherAddr | WlanGetEtherAddr => {
                if a0 != 0 {
                    mem.write_bytes(a0, &LOOPBACK_ETHER_ADDR);
                }
                cpu.write_gpr(reg::V0 as u8, 0);
            }
            NetInetInit => {
                self.sys_net.inet_inited = true;
                cpu.write_gpr(reg::V0 as u8, 0);
            }
            NetInetTerm => {
                self.sys_net.inet_inited = false;
                self.sys_net.sockets.clear();
                cpu.write_gpr(reg::V0 as u8, 0);
            }
            NetInetSocket => {
                let fd = self.sys_net.loopback_socket_open();
                cpu.write_gpr(reg::V0 as u8, fd as u32);
            }
            NetInetClose => {
                let ret = self.sys_net.loopback_socket_close(a0 as i32);
                cpu.write_gpr(reg::V0 as u8, ret as u32);
            }
            NetInetBind | NetInetConnect => {
                if let Some(s) = self.sys_net.sockets.iter_mut().find(|s| s.fd == a0 as i32) {
                    s.connected = true;
                    cpu.write_gpr(reg::V0 as u8, 0);
                } else {
                    cpu.write_gpr(reg::V0 as u8, u32::MAX);
                }
            }
            NetInetSend | NetInetSendto => {
                let n = self.sys_net.loopback_send(a0 as i32, a1, a2, mem);
                cpu.write_gpr(reg::V0 as u8, n as u32);
            }
            NetInetRecv | NetInetRecvfrom => {
                let n = self.sys_net.loopback_recv(a0 as i32, a1, a2, mem);
                cpu.write_gpr(reg::V0 as u8, n as u32);
            }
            NetInetSelect => {
                let ready = self
                    .sys_net
                    .sockets
                    .iter()
                    .filter(|s| !s.rx_queue.is_empty())
                    .count() as u32;
                cpu.write_gpr(reg::V0 as u8, ready);
            }
            NetInetGetErrno => {
                cpu.write_gpr(reg::V0 as u8, self.sys_net.last_net_errno as u32);
            }
            NetApctlInit => {
                self.sys_net.apctl_inited = true;
                self.sys_net.apctl_state = 0;
                cpu.write_gpr(reg::V0 as u8, 0);
            }
            NetApctlTerm => {
                self.sys_net.apctl_inited = false;
                self.sys_net.apctl_state = 0;
                cpu.write_gpr(reg::V0 as u8, 0);
            }
            NetApctlConnect => {
                self.sys_net.apctl_state = 4; // PSP_NET_APCTL_STATE_GOT_IP
                cpu.write_gpr(reg::V0 as u8, 0);
            }
            NetApctlDisconnect => {
                self.sys_net.apctl_state = 0;
                cpu.write_gpr(reg::V0 as u8, 0);
            }
            NetApctlGetState => {
                if a0 != 0 {
                    mem.write32(a0, self.sys_net.apctl_state as u32);
                }
                cpu.write_gpr(reg::V0 as u8, 0);
            }
            NetApctlGetInfo => {
                if a1 != 0 {
                    if a0 == 8 {
                        // PSP_NET_APCTL_INFO_IP
                        mem.write_cstr(a1, 16, "127.0.0.1");
                    } else if a0 == 10 {
                        // SUBNETMASK
                        mem.write_cstr(a1, 16, "255.0.0.0");
                    } else {
                        mem.write32(a1, 0);
                    }
                }
                cpu.write_gpr(reg::V0 as u8, 0);
            }
            WlanGetSwitchState | WlanDevIsPowerOn => {
                cpu.write_gpr(reg::V0 as u8, 1);
            }
            NetAdhocInit => {
                self.sys_net.adhoc_inited = true;
                cpu.write_gpr(reg::V0 as u8, 0);
            }
            NetAdhocTerm => {
                self.sys_net.adhoc_inited = false;
                cpu.write_gpr(reg::V0 as u8, 0);
            }
            NetAdhocPdpCreate => {
                let fd = self.sys_net.loopback_socket_open();
                if let Some(s) = self.sys_net.sockets.iter_mut().find(|s| s.fd == fd) {
                    s.port = a1 as u16;
                }
                cpu.write_gpr(reg::V0 as u8, fd as u32);
            }
            NetAdhocPdpDelete => {
                let ret = self.sys_net.loopback_socket_close(a0 as i32);
                cpu.write_gpr(reg::V0 as u8, ret as u32);
            }
            NetAdhocPdpSend => {
                let n = self.sys_net.loopback_send(a0 as i32, a3, t0, mem);
                cpu.write_gpr(reg::V0 as u8, if n >= 0 { 0 } else { u32::MAX });
            }
            NetAdhocPdpRecv => {
                let max_len = if t0 != 0 { mem.read32(t0) } else { 0 };
                let n = self.sys_net.loopback_recv(a0 as i32, a3, max_len, mem);
                if n > 0 {
                    if a1 != 0 {
                        mem.write_bytes(a1, &LOOPBACK_ETHER_ADDR);
                    }
                    if t0 != 0 {
                        mem.write32(t0, n as u32);
                    }
                    cpu.write_gpr(reg::V0 as u8, 0);
                } else {
                    cpu.write_gpr(reg::V0 as u8, 0x8041_0709); // WOULD_BLOCK
                }
            }
            NetAdhocctlInit => {
                self.sys_net.adhocctl_inited = true;
                self.sys_net.adhocctl_state = 0;
                cpu.write_gpr(reg::V0 as u8, 0);
            }
            NetAdhocctlTerm => {
                self.sys_net.adhocctl_inited = false;
                self.sys_net.adhocctl_state = 0;
                cpu.write_gpr(reg::V0 as u8, 0);
            }
            NetAdhocctlCreate | NetAdhocctlConnect => {
                self.sys_net.adhocctl_group = if a0 != 0 {
                    mem.read_cstr(a0, 16)
                } else {
                    String::from("LOOPBACK")
                };
                self.sys_net.adhocctl_state = 1; // Connected
                cpu.write_gpr(reg::V0 as u8, 0);
            }
            NetAdhocctlDisconnect => {
                self.sys_net.adhocctl_state = 0;
                cpu.write_gpr(reg::V0 as u8, 0);
            }
            NetAdhocctlGetState => {
                if a0 != 0 {
                    mem.write32(a0, self.sys_net.adhocctl_state as u32);
                }
                cpu.write_gpr(reg::V0 as u8, 0);
            }
            NetAdhocctlGetPeerList => {
                if a0 != 0 {
                    mem.write32(a0, 0); // 0 remote peers in local loopback
                }
                cpu.write_gpr(reg::V0 as u8, 0);
            }
            NetAdhocMatchingInit => {
                self.sys_net.adhoc_matching_inited = true;
                cpu.write_gpr(reg::V0 as u8, 0);
            }
            NetAdhocMatchingTerm => {
                self.sys_net.adhoc_matching_inited = false;
                self.sys_net.adhoc_matching_running = false;
                cpu.write_gpr(reg::V0 as u8, 0);
            }
            NetAdhocMatchingCreate => {
                cpu.write_gpr(reg::V0 as u8, 1);
            }
            NetAdhocMatchingDelete => {
                self.sys_net.adhoc_matching_running = false;
                cpu.write_gpr(reg::V0 as u8, 0);
            }
            NetAdhocMatchingStart => {
                self.sys_net.adhoc_matching_running = true;
                cpu.write_gpr(reg::V0 as u8, 0);
            }
            NetAdhocMatchingStop => {
                self.sys_net.adhoc_matching_running = false;
                cpu.write_gpr(reg::V0 as u8, 0);
            }
        }

        if yield_now {
            self.should_yield = true;
            SyscallAction::Yield
        } else {
            SyscallAction::Continue
        }
    }
}
