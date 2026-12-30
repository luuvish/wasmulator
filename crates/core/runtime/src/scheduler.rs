// SPDX-License-Identifier: MIT
//! Fixed-capacity, stack-allocated event scheduler with zero heap allocation in hot paths.

use core::fmt;
use serde::{Deserialize, Serialize};

/// Returned when inserting into an [`EventScheduler`] that has reached its fixed capacity `CAP`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct SchedulerFullError;

impl fmt::Display for SchedulerFullError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("event scheduler capacity exhausted")
    }
}

impl std::error::Error for SchedulerFullError {}

/// Single pending hardware event with deterministic FIFO tie-breaking (`seq`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScheduledEvent<K> {
    pub cycle: u64,
    pub kind: K,
    pub seq: u64,
}

/// Serializable snapshot of an [`EventScheduler`] for SaveStates.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SchedulerSnapshot<K> {
    pub current_cycle: u64,
    pub next_seq: u64,
    pub events: Vec<ScheduledEvent<K>>,
}

/// Stack-allocated, fixed-capacity priority scheduler for CPU/PPU/APU/DMA/IRQ timing.
///
/// Designed for zero heap allocation and branch-light `next_event_cycle()` checks in CPU inner
/// loops. Events sharing the exact same target cycle are popped deterministically in insertion
/// order (`seq`).
#[derive(Clone, Debug)]
pub struct EventScheduler<K: Copy + Eq, const CAP: usize = 32> {
    current_cycle: u64,
    next_cycle: u64,
    next_seq: u64,
    len: usize,
    entries: [Option<ScheduledEvent<K>>; CAP],
}

impl<K: Copy + Eq, const CAP: usize> EventScheduler<K, CAP> {
    /// Creates an empty scheduler starting at master cycle `0`.
    pub const fn new() -> Self {
        Self {
            current_cycle: 0,
            next_cycle: u64::MAX,
            next_seq: 0,
            len: 0,
            entries: [None; CAP],
        }
    }

    /// Clears all pending events and resets the cycle clock to `0`.
    pub fn reset(&mut self) {
        self.current_cycle = 0;
        self.next_cycle = u64::MAX;
        self.next_seq = 0;
        self.len = 0;
        for slot in &mut self.entries {
            *slot = None;
        }
    }

    #[inline(always)]
    pub const fn current_cycle(&self) -> u64 {
        self.current_cycle
    }

    /// Cached cycle of the earliest pending event, or `u64::MAX` if empty.
    #[inline(always)]
    pub const fn next_event_cycle(&self) -> u64 {
        self.next_cycle
    }

    #[inline(always)]
    pub const fn cycles_until_next_event(&self) -> u64 {
        self.next_cycle.saturating_sub(self.current_cycle)
    }

    #[inline(always)]
    pub const fn len(&self) -> usize {
        self.len
    }

    #[inline(always)]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline(always)]
    pub const fn capacity(&self) -> usize {
        CAP
    }

    #[inline(always)]
    pub fn advance_by(&mut self, cycles: u64) {
        self.current_cycle = self.current_cycle.saturating_add(cycles);
    }

    #[inline(always)]
    pub fn advance_to(&mut self, cycle: u64) {
        if cycle > self.current_cycle {
            self.current_cycle = cycle;
        }
    }

    /// Schedules an event at absolute master `cycle` (allowing multiple events of the same `kind`).
    pub fn schedule_at(&mut self, cycle: u64, kind: K) -> Result<(), SchedulerFullError> {
        if self.len >= CAP {
            return Err(SchedulerFullError);
        }
        let seq = self.next_seq;
        self.next_seq = self.next_seq.wrapping_add(1);
        let new_ev = ScheduledEvent { cycle, kind, seq };

        // Keep `entries[..len]` sorted descending by `(cycle, seq)` so the earliest event is
        // always at `entries[len - 1]` — making `pop_due()` O(1) with zero shifting!
        let mut insert_pos = self.len;
        while insert_pos > 0 {
            let prev = self.entries[insert_pos - 1].unwrap();
            if (prev.cycle, prev.seq) < (new_ev.cycle, new_ev.seq) {
                self.entries[insert_pos] = Some(prev);
                insert_pos -= 1;
            } else {
                break;
            }
        }
        self.entries[insert_pos] = Some(new_ev);
        self.len += 1;
        self.refresh_next_cycle();
        Ok(())
    }

    /// Schedules an event at `current_cycle + delta`.
    #[inline]
    pub fn schedule_after(&mut self, delta: u64, kind: K) -> Result<(), SchedulerFullError> {
        self.schedule_at(self.current_cycle.saturating_add(delta), kind)
    }

    /// Cancels any existing pending event with `kind` and schedules a fresh one at `cycle`.
    pub fn schedule_unique_at(&mut self, cycle: u64, kind: K) -> Result<(), SchedulerFullError> {
        self.cancel(kind);
        self.schedule_at(cycle, kind)
    }

    /// Cancels any existing pending event with `kind` and schedules a fresh one at `current + delta`.
    #[inline]
    pub fn schedule_unique_after(&mut self, delta: u64, kind: K) -> Result<(), SchedulerFullError> {
        self.schedule_unique_at(self.current_cycle.saturating_add(delta), kind)
    }

    /// Cancels all pending events matching `kind`. Returns `true` if at least one was removed.
    pub fn cancel(&mut self, kind: K) -> bool {
        let mut write = 0usize;
        let mut removed = false;
        for read in 0..self.len {
            let ev = self.entries[read].unwrap();
            if ev.kind == kind {
                removed = true;
            } else {
                self.entries[write] = Some(ev);
                write += 1;
            }
        }
        for i in write..self.len {
            self.entries[i] = None;
        }
        self.len = write;
        if removed {
            self.refresh_next_cycle();
        }
        removed
    }

    /// Returns `true` if at least one event is due at or before `current_cycle`.
    #[inline(always)]
    pub const fn has_due_event(&self) -> bool {
        self.current_cycle >= self.next_cycle
    }

    /// Pops the earliest event with `event.cycle <= current_cycle`, or `None`.
    #[inline]
    pub fn pop_due(&mut self) -> Option<ScheduledEvent<K>> {
        if self.len == 0 || self.current_cycle < self.next_cycle {
            return None;
        }
        self.len -= 1;
        let ev = self.entries[self.len].take();
        self.refresh_next_cycle();
        ev
    }

    /// Advances `current_cycle` to the earliest pending event and pops it.
    #[inline]
    pub fn pop_next(&mut self) -> Option<ScheduledEvent<K>> {
        if self.len == 0 {
            return None;
        }
        self.len -= 1;
        let ev = self.entries[self.len].take()?;
        if ev.cycle > self.current_cycle {
            self.current_cycle = ev.cycle;
        }
        self.refresh_next_cycle();
        Some(ev)
    }

    /// Peeks at the earliest pending event without removing it.
    #[inline]
    pub fn peek_next(&self) -> Option<ScheduledEvent<K>> {
        if self.len == 0 {
            None
        } else {
            self.entries[self.len - 1]
        }
    }

    /// Exports pending state into a serializable [`SchedulerSnapshot`].
    pub fn snapshot(&self) -> SchedulerSnapshot<K> {
        let mut events = Vec::with_capacity(self.len);
        // Export earliest-first for readability.
        for i in (0..self.len).rev() {
            if let Some(ev) = self.entries[i] {
                events.push(ev);
            }
        }
        SchedulerSnapshot {
            current_cycle: self.current_cycle,
            next_seq: self.next_seq,
            events,
        }
    }

    /// Restores scheduler state deterministically from a [`SchedulerSnapshot`].
    pub fn restore(&mut self, snap: &SchedulerSnapshot<K>) -> Result<(), SchedulerFullError> {
        if snap.events.len() > CAP {
            return Err(SchedulerFullError);
        }
        self.reset();
        self.current_cycle = snap.current_cycle;
        self.next_seq = snap.next_seq;
        // Re-insert keeping exact `(cycle, seq)` ordering.
        for &ev in &snap.events {
            let mut insert_pos = self.len;
            while insert_pos > 0 {
                let prev = self.entries[insert_pos - 1].unwrap();
                if (prev.cycle, prev.seq) < (ev.cycle, ev.seq) {
                    self.entries[insert_pos] = Some(prev);
                    insert_pos -= 1;
                } else {
                    break;
                }
            }
            self.entries[insert_pos] = Some(ev);
            self.len += 1;
        }
        self.refresh_next_cycle();
        Ok(())
    }

    #[inline(always)]
    fn refresh_next_cycle(&mut self) {
        self.next_cycle = if self.len == 0 {
            u64::MAX
        } else {
            self.entries[self.len - 1].unwrap().cycle
        };
    }
}

impl<K: Copy + Eq, const CAP: usize> Default for EventScheduler<K, CAP> {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
    enum Ev {
        Scanline,
        ApuFrame,
        Irq,
        Dma,
    }

    #[test]
    fn ordering_tie_breaking_and_cancel() {
        let mut sched: EventScheduler<Ev, 8> = EventScheduler::new();
        sched.schedule_at(341, Ev::Scanline).unwrap();
        sched.schedule_at(100, Ev::Irq).unwrap();
        sched.schedule_at(100, Ev::Dma).unwrap();
        sched.schedule_at(200, Ev::ApuFrame).unwrap();

        assert_eq!(sched.next_event_cycle(), 100);
        sched.advance_to(99);
        assert!(sched.pop_due().is_none());

        sched.advance_to(100);
        assert_eq!(sched.pop_due().unwrap().kind, Ev::Irq);
        assert_eq!(sched.pop_due().unwrap().kind, Ev::Dma);
        assert!(sched.pop_due().is_none());

        assert!(sched.cancel(Ev::ApuFrame));
        assert_eq!(sched.next_event_cycle(), 341);
        assert_eq!(sched.pop_next().unwrap().kind, Ev::Scanline);
        assert_eq!(sched.current_cycle(), 341);
        assert!(sched.is_empty());
    }

    #[test]
    fn unique_reschedule_and_snapshot_round_trip() {
        let mut sched: EventScheduler<Ev, 4> = EventScheduler::new();
        sched.schedule_unique_at(500, Ev::Scanline).unwrap();
        sched.schedule_unique_at(250, Ev::Scanline).unwrap();
        sched.schedule_at(400, Ev::Irq).unwrap();
        assert_eq!(sched.len(), 2);

        let snap = sched.snapshot();
        let mut restored: EventScheduler<Ev, 4> = EventScheduler::new();
        restored.restore(&snap).unwrap();
        assert_eq!(restored.pop_next().unwrap().cycle, 250);
        assert_eq!(restored.pop_next().unwrap().cycle, 400);
    }
}
