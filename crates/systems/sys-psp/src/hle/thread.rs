// SPDX-License-Identifier: MIT
//! Clean-room HLE `ThreadManForUser` preemptive/cooperative thread scheduler and synchronization
//! primitives (threads, semaphores, event flags, mutexes, lightweight mutexes, callbacks, alarms,
//! and monotonic microsecond system clock).

use serde::{Deserialize, Serialize};
use wasmulator_cpu_mips_allegrex::{reg, AllegrexState, FpuState, VfpuState};

use crate::bus::{PspMemory, CALLBACK_RET_TRAMPOLINE_ADDR, THREAD_EXIT_TRAMPOLINE_ADDR};
use crate::hle::sysmem::{SysMemState, PSP_SMEM_HIGH};

/// PSP ThreadMan error codes.
pub const SCE_KERNEL_ERROR_WAIT_TIMEOUT: i32 = 0x8002_01A8u32 as i32;
pub const SCE_KERNEL_ERROR_SEMA_ZERO: i32 = 0x8002_01A9u32 as i32;
pub const SCE_KERNEL_ERROR_SEMA_OVF: i32 = 0x8002_01AAu32 as i32;
pub const SCE_KERNEL_ERROR_EVF_COND: i32 = 0x8002_01A5u32 as i32;
pub const SCE_KERNEL_ERROR_MUTEX_FAILED_TO_OWN: i32 = 0x8002_01C4u32 as i32;
pub const SCE_KERNEL_ERROR_UNKNOWN_THID: i32 = 0x8002_0198u32 as i32;
pub const SCE_KERNEL_ERROR_UNKNOWN_SEMID: i32 = 0x8002_019Bu32 as i32;
pub const SCE_KERNEL_ERROR_UNKNOWN_EVFID: i32 = 0x8002_019Cu32 as i32;
pub const SCE_KERNEL_ERROR_UNKNOWN_MUTEXID: i32 = 0x8002_01C0u32 as i32;
pub const SCE_KERNEL_ERROR_UNKNOWN_CBID: i32 = 0x8002_019Fu32 as i32;
pub const SCE_KERNEL_ERROR_UNKNOWN_ALMID: i32 = 0x8002_01A1u32 as i32;

/// PSP EventFlag wait modes.
pub const PSP_EVENT_WAITAND: u32 = 0x00;
pub const PSP_EVENT_WAITOR: u32 = 0x01;
pub const PSP_EVENT_WAITCLEAR: u32 = 0x20;
pub const PSP_EVENT_WAITCLEARALL: u32 = 0x10;

/// Architectural CPU context saved per guest PSP thread.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SavedThreadContext {
    pub gpr: [u32; 32],
    pub pc: u32,
    pub delay_slot_pc: u32,
    pub in_delay_slot: bool,
    pub hi: u32,
    pub lo: u32,
    pub fpu: FpuState,
    pub vfpu: VfpuState,
}

impl Default for SavedThreadContext {
    fn default() -> Self {
        Self {
            gpr: [0; 32],
            pc: 0,
            delay_slot_pc: 0,
            in_delay_slot: false,
            hi: 0,
            lo: 0,
            fpu: FpuState::new(),
            vfpu: VfpuState::new(),
        }
    }
}

impl SavedThreadContext {
    pub fn capture(cpu: &AllegrexState) -> Self {
        Self {
            gpr: cpu.gpr,
            pc: cpu.pc,
            delay_slot_pc: cpu.delay_slot_pc,
            in_delay_slot: cpu.in_delay_slot,
            hi: cpu.hi,
            lo: cpu.lo,
            fpu: cpu.fpu.clone(),
            vfpu: cpu.vfpu.clone(),
        }
    }

    pub fn restore(&self, cpu: &mut AllegrexState) {
        cpu.gpr = self.gpr;
        cpu.gpr[0] = 0;
        cpu.pc = self.pc;
        cpu.delay_slot_pc = self.delay_slot_pc;
        cpu.in_delay_slot = self.in_delay_slot;
        cpu.hi = self.hi;
        cpu.lo = self.lo;
        cpu.fpu = self.fpu.clone();
        cpu.vfpu = self.vfpu.clone();
        cpu.ll_bit = false;
        cpu.halted = false;
    }
}

/// Wait condition blocking a thread in [`ThreadState::Waiting`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum WaitReason {
    Delay {
        wake_us: u64,
    },
    Sleep,
    Vblank {
        target_vcount: u64,
    },
    Sema {
        uid: i32,
        need: i32,
        timeout_us: Option<u64>,
    },
    EventFlag {
        uid: i32,
        bits: u32,
        wait_mode: u32,
        out_bits_addr: u32,
        timeout_us: Option<u64>,
    },
    Mutex {
        uid: i32,
        count: i32,
        timeout_us: Option<u64>,
    },
    LwMutex {
        workarea_addr: u32,
        count: i32,
        timeout_us: Option<u64>,
    },
    ThreadEnd {
        target_uid: i32,
        timeout_us: Option<u64>,
    },
    AudioDrain {
        channel: i32,
        buf_addr: u32,
        left_vol: i32,
        right_vol: i32,
        is_src: bool,
    },
    CtrlRead {
        target_vcount: u64,
        dst_addr: u32,
        count: u32,
        positive: bool,
    },
}

/// Lifecycle state of a PSP kernel thread.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ThreadState {
    Running,
    Ready,
    Waiting {
        reason: WaitReason,
        check_callbacks: bool,
    },
    Suspended,
    Stopped,
    Dormant,
}

impl ThreadState {
    /// PSP `SceKernelThreadInfo::status` bitmask.
    pub fn psp_status_bits(&self) -> u32 {
        match self {
            Self::Running => 0x01,
            Self::Ready => 0x02,
            Self::Waiting { .. } => 0x04,
            Self::Suspended => 0x08,
            Self::Stopped => 0x10,
            Self::Dormant => 0x20,
        }
    }
}

/// Saved return frame when dispatching an HLE guest callback on a thread.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CallbackFrame {
    pub saved: SavedThreadContext,
}

/// Managed PSP guest thread control block.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PspThread {
    pub uid: i32,
    pub name: String,
    pub entry_pc: u32,
    pub init_priority: i32,
    pub priority: i32,
    pub stack_size: u32,
    pub stack_block_uid: i32,
    pub stack_base: u32,
    pub attr: u32,
    pub gp: u32,
    pub state: ThreadState,
    pub exit_status: i32,
    pub wakeup_count: i32,
    pub run_clocks: u64,
    pub ctx: SavedThreadContext,
    pub callback_stack: Vec<CallbackFrame>,
}

/// PSP semaphore object (`sceKernelCreateSema`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PspSema {
    pub uid: i32,
    pub name: String,
    pub attr: u32,
    #[serde(default)]
    pub init_count: i32,
    pub count: i32,
    pub max_count: i32,
}

/// PSP event flag object (`sceKernelCreateEventFlag`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PspEventFlag {
    pub uid: i32,
    pub name: String,
    pub attr: u32,
    #[serde(default)]
    pub init_bits: u32,
    pub bits: u32,
}

/// PSP mutex object (`sceKernelCreateMutex`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PspMutex {
    pub uid: i32,
    pub name: String,
    pub attr: u32,
    pub owner_tid: Option<i32>,
    pub lock_count: i32,
}

/// PSP lightweight mutex object (`sceKernelCreateLwMutex`, keyed by `workarea_addr`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PspLwMutex {
    pub workarea_addr: u32,
    pub name: String,
    pub attr: u32,
    pub owner_tid: Option<i32>,
    pub lock_count: i32,
}

/// PSP callback object (`sceKernelCreateCallback`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PspCallback {
    pub uid: i32,
    pub name: String,
    pub thread_uid: i32,
    pub func_pc: u32,
    pub common_arg: u32,
    pub notify_count: u32,
    pub notify_arg: i32,
}

/// PSP microsecond alarm (`sceKernelSetAlarm`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PspAlarm {
    pub uid: i32,
    pub fire_us: u64,
    pub handler_pc: u32,
    pub common_arg: u32,
    pub fired: bool,
}

/// Complete clean-room `ThreadManForUser` state.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ThreadManState {
    pub threads: Vec<PspThread>,
    pub current_tid: i32,
    pub semas: Vec<PspSema>,
    pub event_flags: Vec<PspEventFlag>,
    pub mutexes: Vec<PspMutex>,
    pub lw_mutexes: Vec<PspLwMutex>,
    pub callbacks: Vec<PspCallback>,
    pub alarms: Vec<PspAlarm>,
    pub next_uid: i32,
    pub system_time_us: u64,
    pub cycle_us_rem: u64,
    pub cpu_intr_enabled: bool,
}

impl Default for ThreadManState {
    fn default() -> Self {
        Self::new()
    }
}

impl ThreadManState {
    pub fn new() -> Self {
        Self {
            threads: Vec::with_capacity(16),
            current_tid: 0,
            semas: Vec::new(),
            event_flags: Vec::new(),
            mutexes: Vec::new(),
            lw_mutexes: Vec::new(),
            callbacks: Vec::new(),
            alarms: Vec::new(),
            next_uid: 0x1000,
            system_time_us: 0,
            cycle_us_rem: 0,
            cpu_intr_enabled: true,
        }
    }

    pub fn reset(&mut self) {
        *self = Self::new();
    }

    #[inline]
    fn alloc_uid(&mut self) -> i32 {
        let uid = self.next_uid;
        self.next_uid = self.next_uid.saturating_add(1);
        uid
    }

    /// Creates and starts the initial main user thread for a loaded ELF/PRX.
    #[allow(clippy::too_many_arguments)]
    pub fn init_main_thread(
        &mut self,
        name: &str,
        entry_pc: u32,
        gp: u32,
        stack_size: u32,
        args: &[u8],
        mem: &mut PspMemory,
        sysmem: &mut SysMemState,
        cpu: &mut AllegrexState,
    ) -> i32 {
        self.reset();
        let uid = self.create_thread(
            name,
            entry_pc,
            32,
            stack_size.max(0x1_0000),
            0x8000_0000,
            gp,
            sysmem,
        );
        let arg_len = args.len() as u32;
        if let Some(t) = self.threads.iter_mut().find(|t| t.uid == uid) {
            let mut sp = t.stack_base.wrapping_add(t.stack_size).wrapping_sub(64) & !0xF;
            let arg_ptr = if !args.is_empty() {
                sp = sp.wrapping_sub((arg_len + 15) & !0xF);
                mem.write_bytes(sp, args);
                sp
            } else {
                0
            };
            t.ctx = SavedThreadContext::default();
            t.ctx.pc = entry_pc;
            t.ctx.gpr[reg::SP] = sp.wrapping_sub(32) & !0xF;
            t.ctx.gpr[reg::GP] = gp;
            t.ctx.gpr[reg::RA] = THREAD_EXIT_TRAMPOLINE_ADDR;
            t.ctx.gpr[reg::A0] = arg_len;
            t.ctx.gpr[reg::A1] = arg_ptr;
            t.state = ThreadState::Running;
            t.ctx.restore(cpu);
        }
        self.current_tid = uid;
        uid
    }

    /// Advances `system_time_us` from executed CPU cycles at `cpu_freq_mhz`.
    #[inline]
    pub fn advance_cycles(&mut self, cycles: u64, cpu_freq_mhz: u32) {
        let mhz = u64::from(cpu_freq_mhz.max(1));
        let total = self.cycle_us_rem.saturating_add(cycles);
        self.system_time_us = self.system_time_us.saturating_add(total / mhz);
        self.cycle_us_rem = total % mhz;
        if let Some(t) = self.threads.iter_mut().find(|t| t.uid == self.current_tid) {
            t.run_clocks = t.run_clocks.saturating_add(cycles);
        }
    }

    /// Returns `true` if any thread is currently `Running` or `Ready`.
    #[inline]
    pub fn has_runnable_thread(&self) -> bool {
        self.threads
            .iter()
            .any(|t| matches!(t.state, ThreadState::Running | ThreadState::Ready))
    }

    /// Returns the earliest `wake_us` across all waiting threads (delay or timed waits) and alarms.
    pub fn earliest_wake_us(&self) -> Option<u64> {
        let mut best: Option<u64> = None;
        for t in &self.threads {
            if let ThreadState::Waiting { reason, .. } = &t.state {
                let ts = match *reason {
                    WaitReason::Delay { wake_us } => Some(wake_us),
                    WaitReason::Sema { timeout_us, .. }
                    | WaitReason::EventFlag { timeout_us, .. }
                    | WaitReason::Mutex { timeout_us, .. }
                    | WaitReason::LwMutex { timeout_us, .. }
                    | WaitReason::ThreadEnd { timeout_us, .. } => timeout_us,
                    _ => None,
                };
                if let Some(w) = ts {
                    best = Some(best.map_or(w, |b| b.min(w)));
                }
            }
        }
        for a in &self.alarms {
            if !a.fired {
                best = Some(best.map_or(a.fire_us, |b| b.min(a.fire_us)));
            }
        }
        best
    }

    /// Checks delayed threads, wait timeouts, VBlank waiters, and alarms at `self.system_time_us`.
    pub fn poll_wakeups(&mut self, vcount: u64) -> bool {
        let now = self.system_time_us;
        let mut woke_any = false;

        for t in &mut self.threads {
            let mut wake_result: Option<i32> = None;
            if let ThreadState::Waiting { reason, .. } = &t.state {
                match *reason {
                    WaitReason::Delay { wake_us } if now >= wake_us => {
                        wake_result = Some(0);
                    }
                    WaitReason::Vblank { target_vcount } if vcount >= target_vcount => {
                        wake_result = Some(0);
                    }
                    WaitReason::Sema {
                        timeout_us: Some(end),
                        ..
                    }
                    | WaitReason::EventFlag {
                        timeout_us: Some(end),
                        ..
                    }
                    | WaitReason::Mutex {
                        timeout_us: Some(end),
                        ..
                    }
                    | WaitReason::LwMutex {
                        timeout_us: Some(end),
                        ..
                    }
                    | WaitReason::ThreadEnd {
                        timeout_us: Some(end),
                        ..
                    } if now >= end => {
                        wake_result = Some(SCE_KERNEL_ERROR_WAIT_TIMEOUT);
                    }
                    _ => {}
                }
            }
            if let Some(ret) = wake_result {
                t.ctx.gpr[reg::V0] = ret as u32;
                t.state = ThreadState::Ready;
                woke_any = true;
            }
        }

        for a in &mut self.alarms {
            if !a.fired && now >= a.fire_us {
                a.fired = true;
            }
        }

        woke_any
    }

    /// Selects the highest-priority (lowest priority number) runnable thread and context-switches
    /// `cpu` if different from `current_tid`. Returns `true` if a runnable thread is active.
    pub fn reschedule(&mut self, cpu: &mut AllegrexState) -> bool {
        // Save outgoing running thread context.
        if let Some(cur) = self.threads.iter_mut().find(|t| t.uid == self.current_tid) {
            if cur.state == ThreadState::Running {
                cur.ctx = SavedThreadContext::capture(cpu);
                cur.state = ThreadState::Ready;
            } else {
                // Waiting / Stopped / Dormant / Suspended: context already saved or capture now.
                if cur.ctx.pc == 0 && cpu.pc != 0 {
                    cur.ctx = SavedThreadContext::capture(cpu);
                }
            }
        }

        // Find best Ready thread (lowest priority number; preserve order for round-robin).
        let mut best_idx: Option<usize> = None;
        let mut best_prio = i32::MAX;
        for (i, t) in self.threads.iter().enumerate() {
            if t.state == ThreadState::Ready && t.priority < best_prio {
                best_prio = t.priority;
                best_idx = Some(i);
            }
        }

        let Some(idx) = best_idx else {
            cpu.halted = true;
            return false;
        };

        // Move chosen thread to Running and rotate it to the back of same-priority peers.
        self.threads[idx].state = ThreadState::Running;
        let next_uid = self.threads[idx].uid;
        self.threads[idx].ctx.restore(cpu);
        self.current_tid = next_uid;
        true
    }

    /// Moves `tid` to the end of `threads` so equal-priority Ready peers run next (round-robin).
    pub fn rotate_thread_to_back(&mut self, tid: i32) {
        if let Some(pos) = self.threads.iter().position(|t| t.uid == tid) {
            let t = self.threads.remove(pos);
            self.threads.push(t);
        }
    }

    // ---- Thread Syscalls ----

    #[allow(clippy::too_many_arguments)]
    pub fn create_thread(
        &mut self,
        name: &str,
        entry_pc: u32,
        init_priority: i32,
        stack_size: u32,
        attr: u32,
        gp: u32,
        sysmem: &mut SysMemState,
    ) -> i32 {
        let clamped_stack = stack_size.clamp(0x1000, 0x0040_0000);
        let block_uid = sysmem.alloc_partition_memory(
            2,
            &format!("stack:{name}"),
            PSP_SMEM_HIGH,
            clamped_stack,
            0,
        );
        if block_uid < 0 {
            return block_uid;
        }
        let stack_base = sysmem.get_block_head_addr(block_uid);
        let uid = self.alloc_uid();
        let prio = init_priority.clamp(8, 111);
        self.threads.push(PspThread {
            uid,
            name: name.to_string(),
            entry_pc,
            init_priority: prio,
            priority: prio,
            stack_size: clamped_stack,
            stack_block_uid: block_uid,
            stack_base,
            attr,
            gp,
            state: ThreadState::Dormant,
            exit_status: 0,
            wakeup_count: 0,
            run_clocks: 0,
            ctx: SavedThreadContext::default(),
            callback_stack: Vec::new(),
        });
        uid
    }

    pub fn start_thread(
        &mut self,
        tid: i32,
        arg_len: u32,
        argp: u32,
        mem: &mut PspMemory,
        cpu: &mut AllegrexState,
    ) -> (i32, bool) {
        // Save caller context before potentially preempting to higher-priority thread.
        if let Some(cur) = self.threads.iter_mut().find(|t| t.uid == self.current_tid) {
            cur.ctx = SavedThreadContext::capture(cpu);
        }

        let Some(pos) = self.threads.iter().position(|t| t.uid == tid) else {
            return (SCE_KERNEL_ERROR_UNKNOWN_THID, false);
        };

        let mut arg_bytes = Vec::new();
        if arg_len > 0 && argp != 0 {
            let capped = (arg_len as usize).min(4096);
            arg_bytes.resize(capped, 0);
            mem.read_bytes(argp, &mut arg_bytes);
        }

        let cur_prio = self
            .threads
            .iter()
            .find(|t| t.uid == self.current_tid)
            .map_or(32, |t| t.priority);

        let target_prio = {
            let t = &mut self.threads[pos];
            let mut sp = t.stack_base.wrapping_add(t.stack_size).wrapping_sub(64) & !0xF;
            let copied_arg_ptr = if !arg_bytes.is_empty() {
                sp = sp.wrapping_sub(((arg_bytes.len() as u32) + 15) & !0xF);
                mem.write_bytes(sp, &arg_bytes);
                sp
            } else {
                0
            };
            t.ctx = SavedThreadContext::default();
            t.ctx.pc = t.entry_pc;
            t.ctx.gpr[reg::SP] = sp.wrapping_sub(32) & !0xF;
            t.ctx.gpr[reg::GP] = t.gp;
            t.ctx.gpr[reg::RA] = THREAD_EXIT_TRAMPOLINE_ADDR;
            t.ctx.gpr[reg::A0] = arg_bytes.len() as u32;
            t.ctx.gpr[reg::A1] = copied_arg_ptr;
            t.state = ThreadState::Ready;
            t.priority
        };

        // Return 0 to caller first, then preempt if started thread has strictly higher priority.
        cpu.write_gpr(reg::V0 as u8, 0);
        if target_prio < cur_prio {
            if let Some(cur) = self.threads.iter_mut().find(|t| t.uid == self.current_tid) {
                cur.ctx = SavedThreadContext::capture(cpu);
            }
            self.reschedule(cpu);
            return (0, true);
        }
        (0, false)
    }

    pub fn exit_thread(
        &mut self,
        status: i32,
        delete_self: bool,
        sysmem: &mut SysMemState,
        cpu: &mut AllegrexState,
    ) {
        let tid = self.current_tid;
        if let Some(pos) = self.threads.iter().position(|t| t.uid == tid) {
            self.threads[pos].exit_status = status;
            self.threads[pos].state = ThreadState::Dormant;
            if delete_self {
                let stack_uid = self.threads[pos].stack_block_uid;
                sysmem.free_partition_memory(stack_uid);
                self.threads.remove(pos);
            }
        }
        self.wake_thread_end_waiters(tid);
        self.reschedule(cpu);
    }

    pub fn delete_thread(&mut self, tid: i32, sysmem: &mut SysMemState) -> i32 {
        if let Some(pos) = self.threads.iter().position(|t| t.uid == tid) {
            let stack_uid = self.threads[pos].stack_block_uid;
            sysmem.free_partition_memory(stack_uid);
            self.threads.remove(pos);
            0
        } else {
            SCE_KERNEL_ERROR_UNKNOWN_THID
        }
    }

    pub fn terminate_thread(&mut self, tid: i32, delete: bool, sysmem: &mut SysMemState) -> i32 {
        let Some(pos) = self.threads.iter().position(|t| t.uid == tid) else {
            return SCE_KERNEL_ERROR_UNKNOWN_THID;
        };
        self.threads[pos].state = ThreadState::Dormant;
        if delete {
            let stack_uid = self.threads[pos].stack_block_uid;
            sysmem.free_partition_memory(stack_uid);
            self.threads.remove(pos);
        }
        self.wake_thread_end_waiters(tid);
        0
    }

    fn wake_thread_end_waiters(&mut self, ended_tid: i32) {
        for t in &mut self.threads {
            if let ThreadState::Waiting {
                reason: WaitReason::ThreadEnd { target_uid, .. },
                ..
            } = t.state
            {
                if target_uid == ended_tid {
                    t.ctx.gpr[reg::V0] = 0;
                    t.state = ThreadState::Ready;
                }
            }
        }
    }

    pub fn wait_current_thread(
        &mut self,
        reason: WaitReason,
        check_callbacks: bool,
        cpu: &mut AllegrexState,
    ) {
        let tid = self.current_tid;
        if let Some(cur) = self.threads.iter_mut().find(|t| t.uid == tid) {
            cur.ctx = SavedThreadContext::capture(cpu);
            cur.state = ThreadState::Waiting {
                reason,
                check_callbacks,
            };
        }
        self.rotate_thread_to_back(tid);
        self.reschedule(cpu);
    }

    pub fn delay_thread(&mut self, us: u32, check_cb: bool, cpu: &mut AllegrexState) {
        if us == 0 {
            // Delay(0): yield to same-priority Ready threads.
            cpu.write_gpr(reg::V0 as u8, 0);
            let tid = self.current_tid;
            if let Some(cur) = self.threads.iter_mut().find(|t| t.uid == tid) {
                cur.ctx = SavedThreadContext::capture(cpu);
                cur.state = ThreadState::Ready;
            }
            self.rotate_thread_to_back(tid);
            self.reschedule(cpu);
            return;
        }
        let wake_us = self.system_time_us.saturating_add(u64::from(us));
        self.wait_current_thread(WaitReason::Delay { wake_us }, check_cb, cpu);
    }

    pub fn sleep_thread(&mut self, check_cb: bool, cpu: &mut AllegrexState) {
        let tid = self.current_tid;
        if let Some(cur) = self.threads.iter_mut().find(|t| t.uid == tid) {
            if cur.wakeup_count > 0 {
                cur.wakeup_count -= 1;
                cpu.write_gpr(reg::V0 as u8, 0);
                return;
            }
        }
        self.wait_current_thread(WaitReason::Sleep, check_cb, cpu);
    }

    pub fn wakeup_thread(&mut self, tid: i32, cpu: &mut AllegrexState) -> (i32, bool) {
        let Some(pos) = self.threads.iter().position(|t| t.uid == tid) else {
            return (SCE_KERNEL_ERROR_UNKNOWN_THID, false);
        };
        let mut woke = false;
        if matches!(
            self.threads[pos].state,
            ThreadState::Waiting {
                reason: WaitReason::Sleep,
                ..
            }
        ) {
            self.threads[pos].ctx.gpr[reg::V0] = 0;
            self.threads[pos].state = ThreadState::Ready;
            woke = true;
        } else {
            self.threads[pos].wakeup_count = self.threads[pos].wakeup_count.saturating_add(1);
        }
        cpu.write_gpr(reg::V0 as u8, 0);
        if woke {
            let cur_prio = self
                .threads
                .iter()
                .find(|t| t.uid == self.current_tid)
                .map_or(32, |t| t.priority);
            if self.threads[pos].priority < cur_prio {
                self.reschedule(cpu);
                return (0, true);
            }
        }
        (0, false)
    }

    // ---- Semaphores ----

    pub fn create_sema(&mut self, name: &str, attr: u32, init_val: i32, max_val: i32) -> i32 {
        let uid = self.alloc_uid();
        self.semas.push(PspSema {
            uid,
            name: name.to_string(),
            attr,
            init_count: init_val,
            count: init_val,
            max_count: max_val.max(init_val),
        });
        uid
    }

    /// Implements `sceKernelReferSemaStatus(semaid, info)`.
    pub fn refer_sema_status(&self, uid: i32, info_addr: u32, mem: &mut PspMemory) -> i32 {
        let Some(sema) = self.semas.iter().find(|s| s.uid == uid) else {
            return SCE_KERNEL_ERROR_UNKNOWN_SEMID;
        };
        if info_addr != 0 {
            let num_wait = self
                .threads
                .iter()
                .filter(|t| {
                    matches!(
                        t.state,
                        ThreadState::Waiting {
                            reason: WaitReason::Sema { uid: suid, .. },
                            ..
                        } if suid == uid
                    )
                })
                .count() as u32;
            mem.write32(info_addr, 56);
            mem.write_cstr(info_addr.wrapping_add(4), 32, &sema.name);
            mem.write32(info_addr.wrapping_add(36), sema.attr);
            mem.write32(info_addr.wrapping_add(40), sema.init_count as u32);
            mem.write32(info_addr.wrapping_add(44), sema.count as u32);
            mem.write32(info_addr.wrapping_add(48), sema.max_count as u32);
            mem.write32(info_addr.wrapping_add(52), num_wait);
        }
        0
    }

    pub fn signal_sema(&mut self, uid: i32, count: i32, cpu: &mut AllegrexState) -> (i32, bool) {
        let Some(sema) = self.semas.iter_mut().find(|s| s.uid == uid) else {
            return (SCE_KERNEL_ERROR_UNKNOWN_SEMID, false);
        };
        let new_count = sema.count.saturating_add(count);
        if new_count > sema.max_count {
            return (SCE_KERNEL_ERROR_SEMA_OVF, false);
        }
        sema.count = new_count;

        let mut woke_higher = false;
        let cur_prio = self
            .threads
            .iter()
            .find(|t| t.uid == self.current_tid)
            .map_or(32, |t| t.priority);

        // Wake matching waiting threads in FIFO order.
        for t in &mut self.threads {
            if let ThreadState::Waiting {
                reason: WaitReason::Sema {
                    uid: suid, need, ..
                },
                ..
            } = t.state
            {
                if suid == uid && sema.count >= need {
                    sema.count -= need;
                    t.ctx.gpr[reg::V0] = 0;
                    t.state = ThreadState::Ready;
                    if t.priority < cur_prio {
                        woke_higher = true;
                    }
                }
            }
        }

        cpu.write_gpr(reg::V0 as u8, 0);
        if woke_higher {
            self.reschedule(cpu);
            return (0, true);
        }
        (0, false)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn wait_sema(
        &mut self,
        uid: i32,
        need: i32,
        timeout_ptr: u32,
        poll_only: bool,
        check_cb: bool,
        mem: &PspMemory,
        cpu: &mut AllegrexState,
    ) -> (i32, bool) {
        let Some(sema) = self.semas.iter_mut().find(|s| s.uid == uid) else {
            return (SCE_KERNEL_ERROR_UNKNOWN_SEMID, false);
        };
        if sema.count >= need {
            sema.count -= need;
            cpu.write_gpr(reg::V0 as u8, 0);
            return (0, false);
        }
        if poll_only {
            return (SCE_KERNEL_ERROR_SEMA_ZERO, false);
        }
        let timeout_us = if timeout_ptr != 0 {
            let t = mem.read32(timeout_ptr);
            Some(self.system_time_us.saturating_add(u64::from(t)))
        } else {
            None
        };
        self.wait_current_thread(
            WaitReason::Sema {
                uid,
                need,
                timeout_us,
            },
            check_cb,
            cpu,
        );
        (0, true)
    }

    pub fn delete_sema(&mut self, uid: i32) -> i32 {
        if let Some(pos) = self.semas.iter().position(|s| s.uid == uid) {
            self.semas.remove(pos);
            0
        } else {
            SCE_KERNEL_ERROR_UNKNOWN_SEMID
        }
    }

    // ---- Event Flags ----

    pub fn create_event_flag(&mut self, name: &str, attr: u32, bits: u32) -> i32 {
        let uid = self.alloc_uid();
        self.event_flags.push(PspEventFlag {
            uid,
            name: name.to_string(),
            attr,
            init_bits: bits,
            bits,
        });
        uid
    }

    /// Implements `sceKernelReferEventFlagStatus(evfid, status)`.
    pub fn refer_event_flag_status(&self, uid: i32, info_addr: u32, mem: &mut PspMemory) -> i32 {
        let Some(evf) = self.event_flags.iter().find(|e| e.uid == uid) else {
            return SCE_KERNEL_ERROR_UNKNOWN_EVFID;
        };
        if info_addr != 0 {
            let num_wait = self
                .threads
                .iter()
                .filter(|t| {
                    matches!(
                        t.state,
                        ThreadState::Waiting {
                            reason: WaitReason::EventFlag { uid: euid, .. },
                            ..
                        } if euid == uid
                    )
                })
                .count() as u32;
            mem.write32(info_addr, 52);
            mem.write_cstr(info_addr.wrapping_add(4), 32, &evf.name);
            mem.write32(info_addr.wrapping_add(36), evf.attr);
            mem.write32(info_addr.wrapping_add(40), evf.init_bits);
            mem.write32(info_addr.wrapping_add(44), evf.bits);
            mem.write32(info_addr.wrapping_add(48), num_wait);
        }
        0
    }

    /// Implements `sceKernelGetThreadmanIdList(type, readbuf, readbufsize, idcount)`.
    pub fn get_threadman_id_list(
        &self,
        list_type: u32,
        readbuf_addr: u32,
        readbuf_size: i32,
        idcount_addr: u32,
        mem: &mut PspMemory,
    ) -> i32 {
        let ids: Vec<i32> = match list_type {
            1 => self.threads.iter().map(|t| t.uid).collect(),
            2 => self.semas.iter().map(|s| s.uid).collect(),
            3 => self.event_flags.iter().map(|e| e.uid).collect(),
            8 => self.callbacks.iter().map(|c| c.uid).collect(),
            10 => self.alarms.iter().map(|a| a.uid).collect(),
            64 => self
                .threads
                .iter()
                .filter(|t| {
                    matches!(
                        t.state,
                        ThreadState::Waiting {
                            reason: WaitReason::Sleep,
                            ..
                        }
                    )
                })
                .map(|t| t.uid)
                .collect(),
            65 => self
                .threads
                .iter()
                .filter(|t| {
                    matches!(
                        t.state,
                        ThreadState::Waiting {
                            reason: WaitReason::Delay { .. },
                            ..
                        }
                    )
                })
                .map(|t| t.uid)
                .collect(),
            66 => self
                .threads
                .iter()
                .filter(|t| t.state == ThreadState::Suspended)
                .map(|t| t.uid)
                .collect(),
            67 => self
                .threads
                .iter()
                .filter(|t| t.state == ThreadState::Dormant)
                .map(|t| t.uid)
                .collect(),
            _ => Vec::new(),
        };

        let total = ids.len();
        if idcount_addr != 0 {
            mem.write32(idcount_addr, total as u32);
        }
        let max_out = readbuf_size.max(0) as usize;
        let written = total.min(max_out);
        if readbuf_addr != 0 {
            for (i, &uid) in ids.iter().take(written).enumerate() {
                mem.write32(readbuf_addr.wrapping_add((i * 4) as u32), uid as u32);
            }
        }
        written as i32
    }

    fn eval_evf(cur_bits: u32, want: u32, mode: u32) -> bool {
        if (mode & PSP_EVENT_WAITOR) != 0 {
            (cur_bits & want) != 0
        } else {
            (cur_bits & want) == want
        }
    }

    pub fn set_event_flag(
        &mut self,
        uid: i32,
        bits: u32,
        mem: &mut PspMemory,
        cpu: &mut AllegrexState,
    ) -> (i32, bool) {
        let Some(evf) = self.event_flags.iter_mut().find(|e| e.uid == uid) else {
            return (SCE_KERNEL_ERROR_UNKNOWN_EVFID, false);
        };
        evf.bits |= bits;

        let cur_prio = self
            .threads
            .iter()
            .find(|t| t.uid == self.current_tid)
            .map_or(32, |t| t.priority);
        let mut woke_higher = false;

        for t in &mut self.threads {
            if let ThreadState::Waiting {
                reason:
                    WaitReason::EventFlag {
                        uid: euid,
                        bits: want,
                        wait_mode,
                        out_bits_addr,
                        ..
                    },
                ..
            } = t.state
            {
                if euid == uid && Self::eval_evf(evf.bits, want, wait_mode) {
                    if out_bits_addr != 0 {
                        mem.write32(out_bits_addr, evf.bits);
                    }
                    if (wait_mode & PSP_EVENT_WAITCLEARALL) != 0 {
                        evf.bits = 0;
                    } else if (wait_mode & PSP_EVENT_WAITCLEAR) != 0 {
                        evf.bits &= !want;
                    }
                    t.ctx.gpr[reg::V0] = 0;
                    t.state = ThreadState::Ready;
                    if t.priority < cur_prio {
                        woke_higher = true;
                    }
                }
            }
        }

        cpu.write_gpr(reg::V0 as u8, 0);
        if woke_higher {
            self.reschedule(cpu);
            return (0, true);
        }
        (0, false)
    }

    pub fn clear_event_flag(&mut self, uid: i32, bits: u32) -> i32 {
        let Some(evf) = self.event_flags.iter_mut().find(|e| e.uid == uid) else {
            return SCE_KERNEL_ERROR_UNKNOWN_EVFID;
        };
        evf.bits &= bits;
        0
    }

    #[allow(clippy::too_many_arguments)]
    pub fn wait_event_flag(
        &mut self,
        uid: i32,
        bits: u32,
        wait_mode: u32,
        out_bits_addr: u32,
        timeout_ptr: u32,
        poll_only: bool,
        check_cb: bool,
        mem: &mut PspMemory,
        cpu: &mut AllegrexState,
    ) -> (i32, bool) {
        let Some(evf) = self.event_flags.iter_mut().find(|e| e.uid == uid) else {
            return (SCE_KERNEL_ERROR_UNKNOWN_EVFID, false);
        };
        if Self::eval_evf(evf.bits, bits, wait_mode) {
            if out_bits_addr != 0 {
                mem.write32(out_bits_addr, evf.bits);
            }
            if (wait_mode & PSP_EVENT_WAITCLEARALL) != 0 {
                evf.bits = 0;
            } else if (wait_mode & PSP_EVENT_WAITCLEAR) != 0 {
                evf.bits &= !bits;
            }
            cpu.write_gpr(reg::V0 as u8, 0);
            return (0, false);
        }
        if poll_only {
            return (SCE_KERNEL_ERROR_EVF_COND, false);
        }
        let timeout_us = if timeout_ptr != 0 {
            Some(
                self.system_time_us
                    .saturating_add(u64::from(mem.read32(timeout_ptr))),
            )
        } else {
            None
        };
        self.wait_current_thread(
            WaitReason::EventFlag {
                uid,
                bits,
                wait_mode,
                out_bits_addr,
                timeout_us,
            },
            check_cb,
            cpu,
        );
        (0, true)
    }

    pub fn delete_event_flag(&mut self, uid: i32) -> i32 {
        if let Some(pos) = self.event_flags.iter().position(|e| e.uid == uid) {
            self.event_flags.remove(pos);
            0
        } else {
            SCE_KERNEL_ERROR_UNKNOWN_EVFID
        }
    }

    // ---- Mutexes & Lightweight Mutexes ----

    pub fn create_mutex(&mut self, name: &str, attr: u32, init_count: i32) -> i32 {
        let uid = self.alloc_uid();
        let owner = if init_count > 0 {
            Some(self.current_tid)
        } else {
            None
        };
        self.mutexes.push(PspMutex {
            uid,
            name: name.to_string(),
            attr,
            owner_tid: owner,
            lock_count: init_count.max(0),
        });
        uid
    }

    pub fn lock_mutex(
        &mut self,
        uid: i32,
        count: i32,
        timeout_ptr: u32,
        try_only: bool,
        mem: &PspMemory,
        cpu: &mut AllegrexState,
    ) -> (i32, bool) {
        let tid = self.current_tid;
        let Some(m) = self.mutexes.iter_mut().find(|m| m.uid == uid) else {
            return (SCE_KERNEL_ERROR_UNKNOWN_MUTEXID, false);
        };
        let add = count.max(1);
        if m.owner_tid.is_none() || m.owner_tid == Some(tid) {
            m.owner_tid = Some(tid);
            m.lock_count = m.lock_count.saturating_add(add);
            cpu.write_gpr(reg::V0 as u8, 0);
            return (0, false);
        }
        if try_only {
            return (SCE_KERNEL_ERROR_MUTEX_FAILED_TO_OWN, false);
        }
        let timeout_us = if timeout_ptr != 0 {
            Some(
                self.system_time_us
                    .saturating_add(u64::from(mem.read32(timeout_ptr))),
            )
        } else {
            None
        };
        self.wait_current_thread(
            WaitReason::Mutex {
                uid,
                count: add,
                timeout_us,
            },
            false,
            cpu,
        );
        (0, true)
    }

    pub fn unlock_mutex(&mut self, uid: i32, count: i32, cpu: &mut AllegrexState) -> (i32, bool) {
        let Some(m) = self.mutexes.iter_mut().find(|m| m.uid == uid) else {
            return (SCE_KERNEL_ERROR_UNKNOWN_MUTEXID, false);
        };
        m.lock_count = m.lock_count.saturating_sub(count.max(1));
        if m.lock_count > 0 {
            cpu.write_gpr(reg::V0 as u8, 0);
            return (0, false);
        }
        m.owner_tid = None;
        let mut woke_higher = false;
        let cur_prio = self
            .threads
            .iter()
            .find(|t| t.uid == self.current_tid)
            .map_or(32, |t| t.priority);

        for t in &mut self.threads {
            if let ThreadState::Waiting {
                reason:
                    WaitReason::Mutex {
                        uid: muid, count, ..
                    },
                ..
            } = t.state
            {
                if muid == uid {
                    m.owner_tid = Some(t.uid);
                    m.lock_count = count;
                    t.ctx.gpr[reg::V0] = 0;
                    t.state = ThreadState::Ready;
                    if t.priority < cur_prio {
                        woke_higher = true;
                    }
                    break;
                }
            }
        }
        cpu.write_gpr(reg::V0 as u8, 0);
        if woke_higher {
            self.reschedule(cpu);
            return (0, true);
        }
        (0, false)
    }

    pub fn delete_mutex(&mut self, uid: i32) -> i32 {
        if let Some(pos) = self.mutexes.iter().position(|m| m.uid == uid) {
            self.mutexes.remove(pos);
            0
        } else {
            SCE_KERNEL_ERROR_UNKNOWN_MUTEXID
        }
    }

    pub fn create_lw_mutex(
        &mut self,
        workarea_addr: u32,
        name: &str,
        attr: u32,
        init_count: i32,
        mem: &mut PspMemory,
    ) -> i32 {
        if workarea_addr == 0 {
            return SCE_KERNEL_ERROR_UNKNOWN_MUTEXID;
        }
        let owner = if init_count > 0 {
            Some(self.current_tid)
        } else {
            None
        };
        if let Some(existing) = self
            .lw_mutexes
            .iter_mut()
            .find(|m| m.workarea_addr == workarea_addr)
        {
            existing.name = name.to_string();
            existing.attr = attr;
            existing.owner_tid = owner;
            existing.lock_count = init_count.max(0);
        } else {
            self.lw_mutexes.push(PspLwMutex {
                workarea_addr,
                name: name.to_string(),
                attr,
                owner_tid: owner,
                lock_count: init_count.max(0),
            });
        }
        mem.write32(workarea_addr, init_count.max(0) as u32);
        mem.write32(workarea_addr.wrapping_add(4), owner.unwrap_or(-1) as u32);
        0
    }

    pub fn lock_lw_mutex(
        &mut self,
        workarea_addr: u32,
        count: i32,
        timeout_ptr: u32,
        try_only: bool,
        mem: &mut PspMemory,
        cpu: &mut AllegrexState,
    ) -> (i32, bool) {
        let tid = self.current_tid;
        let Some(m) = self
            .lw_mutexes
            .iter_mut()
            .find(|m| m.workarea_addr == workarea_addr)
        else {
            return (SCE_KERNEL_ERROR_UNKNOWN_MUTEXID, false);
        };
        let add = count.max(1);
        if m.owner_tid.is_none() || m.owner_tid == Some(tid) {
            m.owner_tid = Some(tid);
            m.lock_count = m.lock_count.saturating_add(add);
            mem.write32(workarea_addr, m.lock_count as u32);
            mem.write32(workarea_addr.wrapping_add(4), tid as u32);
            cpu.write_gpr(reg::V0 as u8, 0);
            return (0, false);
        }
        if try_only {
            return (SCE_KERNEL_ERROR_MUTEX_FAILED_TO_OWN, false);
        }
        let timeout_us = if timeout_ptr != 0 {
            Some(
                self.system_time_us
                    .saturating_add(u64::from(mem.read32(timeout_ptr))),
            )
        } else {
            None
        };
        self.wait_current_thread(
            WaitReason::LwMutex {
                workarea_addr,
                count: add,
                timeout_us,
            },
            false,
            cpu,
        );
        (0, true)
    }

    pub fn unlock_lw_mutex(
        &mut self,
        workarea_addr: u32,
        count: i32,
        mem: &mut PspMemory,
        cpu: &mut AllegrexState,
    ) -> (i32, bool) {
        let Some(m) = self
            .lw_mutexes
            .iter_mut()
            .find(|m| m.workarea_addr == workarea_addr)
        else {
            return (SCE_KERNEL_ERROR_UNKNOWN_MUTEXID, false);
        };
        m.lock_count = m.lock_count.saturating_sub(count.max(1));
        if m.lock_count > 0 {
            mem.write32(workarea_addr, m.lock_count as u32);
            cpu.write_gpr(reg::V0 as u8, 0);
            return (0, false);
        }
        m.owner_tid = None;
        mem.write32(workarea_addr, 0);
        mem.write32(workarea_addr.wrapping_add(4), u32::MAX);

        let cur_prio = self
            .threads
            .iter()
            .find(|t| t.uid == self.current_tid)
            .map_or(32, |t| t.priority);
        let mut woke_higher = false;

        for t in &mut self.threads {
            if let ThreadState::Waiting {
                reason:
                    WaitReason::LwMutex {
                        workarea_addr: wa,
                        count,
                        ..
                    },
                ..
            } = t.state
            {
                if wa == workarea_addr {
                    m.owner_tid = Some(t.uid);
                    m.lock_count = count;
                    mem.write32(workarea_addr, count as u32);
                    mem.write32(workarea_addr.wrapping_add(4), t.uid as u32);
                    t.ctx.gpr[reg::V0] = 0;
                    t.state = ThreadState::Ready;
                    if t.priority < cur_prio {
                        woke_higher = true;
                    }
                    break;
                }
            }
        }
        cpu.write_gpr(reg::V0 as u8, 0);
        if woke_higher {
            self.reschedule(cpu);
            return (0, true);
        }
        (0, false)
    }

    pub fn delete_lw_mutex(&mut self, workarea_addr: u32) -> i32 {
        if let Some(pos) = self
            .lw_mutexes
            .iter()
            .position(|m| m.workarea_addr == workarea_addr)
        {
            self.lw_mutexes.remove(pos);
            0
        } else {
            SCE_KERNEL_ERROR_UNKNOWN_MUTEXID
        }
    }

    // ---- Callbacks & Alarms ----

    pub fn create_callback(&mut self, name: &str, func_pc: u32, common_arg: u32) -> i32 {
        let uid = self.alloc_uid();
        self.callbacks.push(PspCallback {
            uid,
            name: name.to_string(),
            thread_uid: self.current_tid,
            func_pc,
            common_arg,
            notify_count: 0,
            notify_arg: 0,
        });
        uid
    }

    pub fn notify_callback(&mut self, uid: i32, arg: i32) -> i32 {
        let Some(cb) = self.callbacks.iter_mut().find(|c| c.uid == uid) else {
            return SCE_KERNEL_ERROR_UNKNOWN_CBID;
        };
        cb.notify_count = cb.notify_count.saturating_add(1);
        cb.notify_arg = arg;
        0
    }

    /// Checks and dispatches one pending callback registered on the current thread.
    /// Returns `(dispatched_count, yielded)`.
    pub fn check_callback(&mut self, cpu: &mut AllegrexState) -> (i32, bool) {
        let tid = self.current_tid;
        let Some(cb) = self
            .callbacks
            .iter_mut()
            .find(|c| c.thread_uid == tid && c.notify_count > 0 && c.func_pc != 0)
        else {
            return (0, false);
        };
        let count = cb.notify_count as i32;
        let arg = cb.notify_arg;
        let common = cb.common_arg;
        let func_pc = cb.func_pc;
        cb.notify_count = 0;

        // Push current context so returning via CALLBACK_RET_TRAMPOLINE restores caller cleanly.
        let mut saved = SavedThreadContext::capture(cpu);
        saved.gpr[reg::V0] = 1; // sceKernelCheckCallback returns >0 when callback ran
        if let Some(t) = self.threads.iter_mut().find(|t| t.uid == tid) {
            t.callback_stack.push(CallbackFrame { saved });
        }
        cpu.gpr[reg::A0] = count as u32;
        cpu.gpr[reg::A1] = arg as u32;
        cpu.gpr[reg::A2] = common;
        cpu.gpr[reg::RA] = CALLBACK_RET_TRAMPOLINE_ADDR;
        cpu.pc = func_pc;
        cpu.in_delay_slot = false;
        cpu.delay_slot_pc = 0;
        (1, true)
    }

    /// Restores caller context when a guest callback returns to `CALLBACK_RET_TRAMPOLINE_ADDR`.
    pub fn finish_callback_return(&mut self, cpu: &mut AllegrexState) {
        let tid = self.current_tid;
        if let Some(t) = self.threads.iter_mut().find(|t| t.uid == tid) {
            if let Some(frame) = t.callback_stack.pop() {
                frame.saved.restore(cpu);
            }
        }
    }

    pub fn set_alarm(&mut self, delay_us: u32, handler_pc: u32, common_arg: u32) -> i32 {
        let uid = self.alloc_uid();
        self.alarms.push(PspAlarm {
            uid,
            fire_us: self.system_time_us.saturating_add(u64::from(delay_us)),
            handler_pc,
            common_arg,
            fired: false,
        });
        uid
    }

    pub fn cancel_alarm(&mut self, uid: i32) -> i32 {
        if let Some(pos) = self.alarms.iter().position(|a| a.uid == uid) {
            self.alarms.remove(pos);
            0
        } else {
            SCE_KERNEL_ERROR_UNKNOWN_ALMID
        }
    }
}
