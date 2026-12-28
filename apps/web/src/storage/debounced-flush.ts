// SPDX-License-Identifier: MIT
// 2-second debounced auto-flush scheduler + immediate flush on pause/pagehide/visibilitychange(hidden).

export type FlushReason =
  | "debounce-2s"
  | "pause"
  | "manual-save"
  | "eject"
  | "pagehide"
  | "visibility-hidden";

export interface FlushStatus {
  readonly dirty: boolean;
  readonly flushing: boolean;
  readonly flushCount: number;
  readonly lastFlushedAt: number | null;
  readonly lastReason: FlushReason | null;
}

export class DebouncedFlushController {
  readonly debounceMs: number;
  private readonly onFlush: (reason: FlushReason) => Promise<void> | void;
  private dirty = false;
  private flushing = false;
  private pendingImmediate = false;
  private timerId: ReturnType<typeof setTimeout> | null = null;
  private flushCount = 0;
  private lastFlushedAt: number | null = null;
  private lastReason: FlushReason | null = null;
  private readonly listeners = new Set<(status: FlushStatus) => void>();

  constructor(
    onFlush: (reason: FlushReason) => Promise<void> | void,
    debounceMs = 2000,
  ) {
    this.onFlush = onFlush;
    this.debounceMs = Math.max(50, debounceMs);
  }

  onStatus(listener: (status: FlushStatus) => void): () => void {
    this.listeners.add(listener);
    return () => this.listeners.delete(listener);
  }

  markDirty(): void {
    this.dirty = true;
    this.clearTimer();
    this.timerId = setTimeout(() => {
      this.timerId = null;
      void this.flushNow("debounce-2s");
    }, this.debounceMs);
    this.emit();
  }

  async flushNow(reason: FlushReason): Promise<boolean> {
    this.clearTimer();
    if (!this.dirty && reason !== "manual-save") {
      return false;
    }
    if (this.flushing) {
      this.pendingImmediate = true;
      return false;
    }

    this.flushing = true;
    this.dirty = false;
    this.emit();

    try {
      await this.onFlush(reason);
      this.flushCount++;
      this.lastFlushedAt = Date.now();
      this.lastReason = reason;
      return true;
    } catch (err) {
      // Restore dirty bit so data is not silently lost on transient failure
      this.dirty = true;
      throw err;
    } finally {
      this.flushing = false;
      this.emit();
      if (this.pendingImmediate && this.dirty) {
        this.pendingImmediate = false;
        void this.flushNow(reason);
      }
    }
  }

  getStatus(): FlushStatus {
    return {
      dirty: this.dirty,
      flushing: this.flushing,
      flushCount: this.flushCount,
      lastFlushedAt: this.lastFlushedAt,
      lastReason: this.lastReason,
    };
  }

  dispose(): void {
    this.clearTimer();
    this.listeners.clear();
  }

  private clearTimer(): void {
    if (this.timerId !== null) {
      clearTimeout(this.timerId);
      this.timerId = null;
    }
  }

  private emit(): void {
    const snapshot = this.getStatus();
    for (const listener of this.listeners) {
      listener(snapshot);
    }
  }
}

/**
 * Attaches browser lifecycle hooks (`pagehide`, `visibilitychange(hidden)`)
 * to trigger an immediate flush without losing battery saves or floppy writes.
 */
export function attachLifecycleFlushHooks(
  triggerFlush: (reason: FlushReason) => void,
): () => void {
  if (typeof window === "undefined" || typeof document === "undefined") {
    return () => {};
  }
  const onPageHide = (): void => triggerFlush("pagehide");
  const onVisibility = (): void => {
    if (document.visibilityState === "hidden") {
      triggerFlush("visibility-hidden");
    }
  };
  window.addEventListener("pagehide", onPageHide);
  document.addEventListener("visibilitychange", onVisibility);
  return () => {
    window.removeEventListener("pagehide", onPageHide);
    document.removeEventListener("visibilitychange", onVisibility);
  };
}
